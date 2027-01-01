"""GPU entry points for the spin-mixed AIMP workflow."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from queue import SimpleQueue
import numpy as np
from pyscf import mcscf
from pyscf.lib import logger
from pyscf.fci.addons import _unpack_nelec
from embed_sim import sa_gpu, sacasscf_mixer as cpu
from embed_sim.sacasscf_mixer import _fixed_hcore_reference


def sacasscf_mixer(mf, ncas, nelec, statelis=None, weights=None, fix_spin_shift=0.5):
    from .spin_utils import gen_statelis
    if statelis is not None:
        counts = np.asarray(statelis)
        maximum = gen_statelis(ncas, nelec)
        if (counts.ndim != 1 or counts.dtype.kind not in 'iu' or len(counts) > len(maximum)
                or not counts.any() or np.any(counts < 0) or np.any(counts > maximum[:len(counts)])):
            raise ValueError(f"Invalid roots by 2S: {statelis}, maxima {maximum.tolist()}")
        statelis = counts.tolist()
    mc = cpu.sacasscf_mixer(mf, ncas, nelec, statelis, weights, fix_spin_shift)
    mc.conv_tol = 1e-10
    mc.conv_tol_grad = 1e-6
    mc.max_cycle_macro = 800

    def kernel(mo_coeff=None):
        mo = mc.mo_coeff if mo_coeff is None else mo_coeff
        result = sa_gpu.optimize(mf, mo, ncas, nelec, statelis, weights,
                                 fix_spin_shift=fix_spin_shift, conv_tol=mc.conv_tol,
                                 conv_tol_grad=mc.conv_tol_grad, max_cycle_macro=mc.max_cycle_macro)
        mc.__dict__.update(result.__dict__)
        return mc.e_tot, mc.e_cas, mc.ci, mc.mo_coeff, mc.mo_energy

    mc.kernel = kernel
    return mc


def sacasscf_nevpt2(mc, method='SC', ngpu=None):
    """Distribute independent spin-resolved roots over visible GPUs."""
    import cupy as cp
    from embed_sim.df import DFNEVPT
    from . import df_pt_gpu
    if method.upper() != 'SC' or not getattr(mc._scf, 'with_df', None):
        raise ValueError('GPU root parallelism requires DF SC-NEVPT2')
    if not np.all(mc.converged):
        raise RuntimeError('Unconverged SA-CASSCF')
    visible = cp.cuda.runtime.getDeviceCount()
    if ngpu is None:
        ngpu = visible
    if not 1 <= ngpu <= visible:
        raise ValueError('Check visible GPUs')
    from .packed_df import release
    release(mc._scf.with_df)
    ref = _fixed_hcore_reference(mc)
    tasks = SimpleQueue()
    total = 0
    for spin, root, ci in _casci_roots(ref):
        tasks.put((total, spin, root, ci))
        total += 1
    count = min(ngpu, total)
    energies = np.empty(total)
    for _ in range(count):
        tasks.put(None)

    def worker(device):
        with cp.cuda.Device(device):
            while True:
                task = tasks.get()
                if task is None:
                    return
                index, spin, root, ci = task
                pt = DFNEVPT(_copy_casci(ci), root=root, spin=spin)
                pt.verbose = logger.INFO-1
                energies[index] = df_pt_gpu.kernel(pt, DFNEVPT._cpu_kernel, device=device)
                logger.info(mc, 'GPU %d spin %d root %d SC %.15g',
                            device, spin, root, energies[index])

    if count:
        with ThreadPoolExecutor(max_workers=count) as pool:
            list(pool.map(worker, range(count)))
    return energies


def _casci_roots(ref):
    """Keep the spin and root order of the state-average solver."""
    for solver in ref.fcisolver.fcisolvers:
        spin = solver.spin
        nelecas = _unpack_nelec(ref.nelecas, spin)
        ci = mcscf.CASCI(ref._scf, ref.ncas, nelecas)
        ci.fcisolver.spin = spin
        ci.fix_spin_(shift=0.5, ss=spin/2*(spin/2+1))
        ci.fcisolver.nroots = solver.nroots
        ci.kernel(ref.mo_coeff.copy())
        if not np.all(ci.converged):
            raise RuntimeError('CASCI failed to converge')
        for root in range(solver.nroots):
            yield spin, root, ci


def _copy_casci(ci):
    """Canonicalization changes orbitals and CI vectors independently for each root."""
    obj = copy(ci)
    obj.mo_coeff = ci.mo_coeff.copy()
    obj.fcisolver = copy(ci.fcisolver)
    obj.ci = [v.copy() for v in ci.ci] if isinstance(ci.ci, list) else ci.ci.copy()
    return obj


def density_fit(mf, auxbasis=None):
    """Generate high-l factors with libcint and contract ROHF densities on CUDA."""
    fitted = mf.density_fit(auxbasis=auxbasis)
    # DF.loop builds the factors on first use and honours a supplied _cderi.
    return attach_df_jk(fitted, fitted.mol.nao)


def attach_df_jk(fitted, n):
    """Use existing packed factors, including those of a basis-free DMET reference."""
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import unpack_tril
    from .packed_df import packed_blocks
    from pyscf.df.df_jk import _DFHF

    def get_jk(mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if omega is not None or hermi != 1 or (mol is not None and mol is not fitted.mol):
            return _DFHF.get_jk(fitted, mol, dm, hermi, with_j, with_k, omega)
        if dm is None:
            dm = fitted.make_rdm1()
        if dm.shape[-2:] != (n, n):
            raise ValueError("Density does not match DF orbital dimension")
        if np.iscomplexobj(dm) or dm.dtype != np.float64:
            return _DFHF.get_jk(fitted, mol, dm, hermi, with_j, with_k, omega)
        dms = cp.asarray(dm).reshape(-1, n, n)
        vj = vk = None
        if with_j:
            # Off-diagonal AO pairs contribute twice to the Coulomb density.
            i, j = cp.tril_indices(n)
            dm_tril = dms[:, i, j] + dms[:, j, i]
            dm_tril[:, i == j] *= .5
            vj_tril = cp.zeros_like(dm_tril)
        if with_k:
            vk = cp.zeros_like(dms)

        for eri1 in packed_blocks(fitted.with_df, 128):
            if with_j:
                rho = dm_tril @ eri1.T
                vj_tril += rho @ eri1
            if with_k:
                lij = unpack_tril(eri1)
                lmat = lij.reshape(-1, n)
                for vk1, dm1 in zip(vk, dms):
                    vk1 += lmat.T @ (dm1 @ lij).reshape(lmat.shape)
        if with_j:
            vj = cp.asnumpy(unpack_tril(vj_tril)).reshape(dm.shape)
        if with_k:
            vk = cp.asnumpy(vk).reshape(dm.shape)
        return vj, vk

    get_jk.full_df_jk = True
    fitted.get_jk = get_jk
    return fitted
