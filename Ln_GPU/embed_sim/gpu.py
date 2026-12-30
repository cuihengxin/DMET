"""GPU entry points for the spin-mixed AIMP workflow."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import numpy as np
from pyscf import mcscf
from pyscf.lib import logger
from pyscf.fci.addons import _unpack_nelec
from embed_sim import sa_gpu, sacasscf_mixer as cpu
from embed_sim.sacasscf_mixer import _fixed_hcore_reference


def sacasscf_mixer(mf, ncas, nelec, statelis=None, weights=None, fix_spin_shift=0.5):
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
    from src import df_pt_gpu
    if method.upper() != 'SC' or not getattr(mc._scf, 'with_df', None):
        raise ValueError('GPU root parallelism requires DF SC-NEVPT2')
    if not np.all(mc.converged):
        raise RuntimeError('Unconverged SA-CASSCF')
    visible = cp.cuda.runtime.getDeviceCount()
    if ngpu is None:
        ngpu = visible
    if not 1 <= ngpu <= visible:
        raise ValueError('Check visible GPUs')
    ref = _fixed_hcore_reference(mc)
    energies = []
    for solver in ref.fcisolver.fcisolvers:
        spin = solver.spin
        ci = mcscf.CASCI(ref._scf, ref.ncas, _unpack_nelec(ref.nelecas, spin))
        ci.fcisolver.spin = spin
        ci.fix_spin_(shift=0.5, ss=spin/2*(spin/2+1))
        ci.fcisolver.nroots = solver.nroots
        ci.kernel(ref.mo_coeff.copy())
        if not np.all(ci.converged):
            raise RuntimeError('CASCI failed to converge')
        count = min(ngpu, solver.nroots)

        def worker(device):
            values = []
            with cp.cuda.Device(device):
                for root in range(device, solver.nroots, count):
                    obj = copy(ci)
                    obj.ci = [v.copy() for v in ci.ci] if isinstance(ci.ci, list) else ci.ci.copy()
                    obj.mo_coeff = ci.mo_coeff.copy()
                    obj.fcisolver = copy(ci.fcisolver)
                    pt = DFNEVPT(obj, root=root, spin=spin)
                    pt.verbose = logger.INFO-1
                    energy = df_pt_gpu.kernel(pt, DFNEVPT._cpu_kernel, device=device)
                    print('GPU', device, 'spin', spin, 'root', root, 'SC', energy, flush=True)
                    values.append((root, energy))
            return values

        with ThreadPoolExecutor(max_workers=count) as pool:
            results = [pair for group in pool.map(worker, range(count)) for pair in group]
        energies.extend(value for _, value in sorted(results))
    return np.asarray(energies)


def density_fit(mf, auxbasis=None):
    """Generate high-l factors with libcint and contract ROHF densities on CUDA."""
    import cupy as cp
    from pyscf import lib
    from pyscf.df.df_jk import _DFHF
    fitted = mf.density_fit(auxbasis=auxbasis)
    fitted.with_df.build()

    def get_jk(mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if omega is not None or hermi != 1 or (mol is not None and mol is not fitted.mol):
            return _DFHF.get_jk(fitted, mol, dm, hermi, with_j, with_k, omega)
        if dm is None:
            dm = fitted.make_rdm1()
        n = fitted.mol.nao
        density = cp.asarray(dm).reshape(-1, n, n)
        j = cp.zeros_like(density) if with_j else None
        k = cp.zeros_like(density) if with_k else None
        for block in fitted.with_df.loop(blksize=128):
            factors = cp.asarray(lib.unpack_tril(block))
            if with_j:
                b = factors.reshape(len(block), -1)
                j += ((density.reshape(len(density), -1) @ b.T) @ b).reshape(j.shape)
            if with_k:
                x = factors.reshape(-1, n)
                for target, d in zip(k, density):
                    target += x.T @ (d @ factors).reshape(x.shape)
        return tuple(None if value is None else cp.asnumpy(value).reshape(dm.shape)
                     for value in (j, k))

    get_jk.full_df_jk = True
    fitted.get_jk = get_jk
    return fitted
