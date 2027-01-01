"""State-averaged DF-CASSCF using GPU4PySCF orbital iterations and the original spin mix."""
from types import MethodType

import numpy as np
from pyscf import lib
from embed_sim.sacasscf_mixer import sacasscf_mixer as cpu_mixer


def sacasscf_mixer(mf, ncas, nelec, statelis=None, weights=None, fix_spin_shift=0.5):
    import cupy as cp
    from gpu4pyscf.mcscf.casscf import _ERIS
    from .cas_gpu import df_cas

    if not getattr(mf, 'with_df', None) or mf.only_dfj:
        raise ValueError('Supply a full DF reference with the original auxiliary basis')
    ref = cpu_mixer(mf, ncas, nelec, statelis, weights, fix_spin_shift)
    mc = df_cas(mf, ncas, nelec, optimize=True, auxbasis=mf.with_df.auxbasis)
    mc.chkfile = None
    mc.energy_nuc = mf.energy_nuc
    h = cp.asarray(mf.get_hcore())
    mc.get_hcore = lambda *args: h
    mc.max_stepsize_scheduler = lambda env: 0.03
    # Generate identical factors on CPU, including high-l Ce auxiliary shells
    # that exceed the installed CUDA integral generator's angular momentum limit.
    import os
    n = mf.mo_coeff.shape[0]
    if h.shape != (n, n) or (not mf.mol.nbas and mf.get_ovlp().shape != (n, n)):
        raise ValueError("Inconsistent orbital, overlap and Hamiltonian dimensions")
    aux = mf.with_df.get_naoaux()
    unit = 8*n*n
    limit = int(os.getenv('AIMP_CAS_BATCH', '0')) or aux
    reserve = max(512*2**20, int(cp.cuda.runtime.memGetInfo()[1]*.10))

    def available():
        pool = cp.get_default_memory_pool()
        free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
        return max(0, free-reserve)

    oom = (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError)

    from gpu4pyscf.lib.cupy_helper import unpack_tril
    from .packed_df import packed_blocks, release

    def contract(build, work):
        """Retry a complete contraction with smaller auxiliary blocks on OOM."""
        nonlocal limit
        mem_per_aux = work + 2*unit
        blksize = min(aux, limit, max(1, (available()-8*unit)//mem_per_aux))
        incore = True
        while True:
            try:
                return build(df_blocks(blksize, incore))
            except oom as err:
                if getattr(err, 'status', 2) != 2 or (blksize == 1 and not incore):
                    raise
            incore = False
            release(mf.with_df)
            limit = blksize = max(1, blksize//2)
            cp.get_default_memory_pool().free_all_blocks()
            lib.logger.warn(mc, 'Retry CAS DF contraction with blksize = %d', blksize)

    def df_blocks(blksize, incore):
        naux = 0
        for eri1 in packed_blocks(mf.with_df, blksize, cache_allowed=incore):
            naux += len(eri1)
            yield unpack_tril(eri1)
        if naux != aux:
            raise RuntimeError('Incomplete DF factors')

    def get_jk(mol, dm, *args, **kwargs):
        dm = cp.asarray(dm)

        def build(blocks):
            vj = cp.zeros_like(dm, dtype=cp.result_type(dm, cp.float64))
            vk = cp.zeros_like(vj)
            for lij in blocks:
                eri1 = lij.reshape(len(lij), -1)
                rho = dm.ravel() @ eri1.T
                vj += (rho @ eri1).reshape(dm.shape)
                lmat = lij.reshape(-1, n)
                vk += lmat.T @ (dm @ lij).reshape(lmat.shape)
            return vj, vk

        return contract(build, n*n*max(8, dm.dtype.itemsize))

    def ao2mo(self, mo_coeff=None, hcore=None):
        # Only (pa|bc) is needed. Transform the general index after summing over L.
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        mo_cas = mo[:, self.ncore:self.ncore+ncas]

        def build(blocks):
            ia_bc = cp.zeros((n*ncas, ncas*ncas), dtype=cp.float64)
            for lij in blocks:
                lia = lij @ mo_cas
                lab = mo_cas.T @ lia
                ia_bc += lia.reshape(len(lij), -1).T @ lab.reshape(len(lij), -1)
                del lia, lab
            paaa = mo.T @ ia_bc.reshape(n, -1)
            return paaa.reshape(mo.shape[1], ncas, ncas, ncas)

        paaa = contract(build, 16*(n*ncas+ncas*ncas))
        return _ERIS(self, mo, paaa, hcore)

    def casci(self, mo_coeff, ci0=None, eris=None, verbose=None, envs=None):
        energy, ci = self.fcisolver.kernel(
            eris.h1eff, cp.asnumpy(eris.aaaa), ncas, self.nelecas,
            ci0=ci0, verbose=verbose, ecore=eris.ecore)
        return energy, energy-eris.ecore, ci

    mc.casci = MethodType(casci, mc)
    mc.get_jk = get_jk
    mc.ao2mo = MethodType(ao2mo, mc)
    # Preserve each spin penalty, all roots and the user's weight ordering.
    mc.fcisolver = ref.fcisolver
    return mc


def optimize(mf, mo, ncas, nelec, statelis=None, weights=None, **kwargs):
    """Return a PySCF state-average object for the existing NEVPT and SISO code."""
    import cupy as cp
    options = {k: kwargs.pop(k) for k in ("conv_tol", "conv_tol_grad", "max_cycle_macro") if k in kwargs}
    gpu = sacasscf_mixer(mf, ncas, nelec, statelis, weights, **kwargs)
    gpu.conv_tol = options.get("conv_tol", 1e-10)
    gpu.conv_tol_grad = options.get("conv_tol_grad", 1e-6)
    gpu.max_cycle_macro = options.get("max_cycle_macro", 800)
    if (getattr(mf, '_gpu_dmet', False) and np.sum(nelec) == 1
            and len(gpu.fcisolver.weights) == ncas
            and np.all(np.asarray(gpu.fcisolver.weights) == 1./ncas)):
        from .dmet_gpu import optimize_one_electron
        mo = optimize_one_electron(gpu, mo)
    gpu.kernel(cp.asarray(mo))
    if not gpu.converged:
        raise RuntimeError('GPU SA-CASSCF failed to converge')
    out = cpu_mixer(mf,ncas,nelec,statelis,weights,**kwargs)
    out.canonicalization = False
    out.mo_coeff = cp.asnumpy(gpu.mo_coeff)
    out.e_tot, out.e_cas, out.ci = out.casci(out.mo_coeff, ci0=gpu.ci, eris=out.ao2mo(out.mo_coeff))
    out.converged = bool(np.all(out.fcisolver.converged))
    if not out.converged or abs(float(gpu.e_tot)-out.e_tot)>1e-7:
        raise RuntimeError(f"CASCI check failed: {gpu.e_tot=} {out.e_tot=} {out.converged=}")
    out.gpu_e_states = np.array(gpu.fcisolver.e_states, copy=True)
    np.testing.assert_allclose(out.gpu_e_states, out.fcisolver.e_states, atol=1e-7, rtol=0)
    return out
