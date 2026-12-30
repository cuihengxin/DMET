"""State-averaged DF-CASSCF using GPU4PySCF orbital iterations and the original spin mix."""
from types import MethodType

import numpy as np
from pyscf import lib
from embed_sim.sacasscf_mixer import sacasscf_mixer as cpu_mixer


def sacasscf_mixer(mf, ncas, nelec, statelis=None, weights=None, fix_spin_shift=0.5):
    import cupy as cp
    from gpu4pyscf.mcscf.casscf import _ERIS
    from src.aimp_gpu import df_cas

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
    n = mf.mol.nao
    aux = mf.with_df.get_naoaux()
    unit = 8*n*n
    limit = int(os.getenv('AIMP_CAS_BATCH', '0')) or aux
    reserve = max(512*2**20, int(cp.cuda.runtime.memGetInfo()[1]*.10))
    factors = None

    def available():
        pool = cp.get_default_memory_pool()
        free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
        return max(0, free-reserve)

    oom = (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError)

    def load_df(target, size):
        offset = 0
        for block in mf.with_df.loop(blksize=size):
            target[offset:offset+len(block)].set(lib.unpack_tril(block))
            offset += len(block)
        if offset != aux:
            raise RuntimeError("Incomplete DF factors")

    # Keep factors resident only if there is room for a useful JK panel.
    if unit*(aux+min(aux,128)+8) <= available():
        try:
            factors = cp.empty((aux,n,n),dtype=cp.float64)
            load_df(factors,min(128,limit))
        except oom as exc:
            if getattr(exc,'status',2) != 2:
                raise
            factors = None
            cp.get_default_memory_pool().free_all_blocks()

    def panels(batch):
        if factors is not None:
            for start in range(0,aux,batch):
                yield factors[start:start+batch]
        else:
            # Keep CPU unpack buffers small even for large GPU panels.
            buf = cp.empty((batch,n,n),dtype=cp.float64)
            used = total = 0
            for block in mf.with_df.loop(blksize=min(batch,128)):
                for start in range(0,len(block),batch):
                    chunk = block[start:start+batch]
                    if used + len(chunk) > batch:
                        yield buf[:used]
                        used = 0
                    buf[used:used+len(chunk)].set(lib.unpack_tril(chunk))
                    used += len(chunk)
                    total += len(chunk)
            if used:
                yield buf[:used]
            if total != aux:
                raise RuntimeError("Incomplete DF factors")

    def contract(fn, work):
        nonlocal factors, limit
        per_row = work + (unit if factors is None else 0)
        batch = min(aux,limit,max(1,(available()-8*unit)//per_row))
        while True:
            try:
                return fn(batch)
            except oom as exc:
                if getattr(exc,'status',2) != 2:
                    raise
                if batch == 1 and factors is None:
                    raise
            # Restart with fresh accumulators so a partial sum is never counted twice.
            if batch == 1:
                factors = None
            limit = batch = max(1,batch//2)
            cp.get_default_memory_pool().free_all_blocks()
            print('CAS DF retry batch',batch,flush=True)

    print('CAS DF',aux,'storage','GPU' if factors is not None else 'host DF',
          'initial JK batch',min(aux,limit,max(1,(available()-8*unit)//(
              unit if factors is not None else 2*unit))),flush=True)

    def get_jk(mol, dm, *args, **kwargs):
        d = cp.asarray(dm)
        def build(batch):
            j = cp.zeros_like(d, dtype=cp.result_type(d, cp.float64))
            k = cp.zeros_like(j)
            for panel in panels(batch):
                b = panel.reshape(len(panel),-1)
                x = panel.reshape(-1,n)
                j += ((d.reshape(-1) @ b.T) @ b).reshape(d.shape)
                k += x.T @ (d @ panel).reshape(x.shape)
            return j, k
        return contract(build, n*n*max(8,d.dtype.itemsize))

    def ao2mo(self, mo_coeff=None, hcore=None):
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        act = mo[:,self.ncore:self.ncore+self.ncas]
        def build(batch):
            ao_aaa = cp.zeros((n*ncas,ncas*ncas),dtype=cp.float64)
            for panel in panels(batch):
                p = panel @ act
                q = act.T @ p
                ao_aaa += p.reshape(len(panel),-1).T @ q.reshape(len(panel),-1)
                del p, q
            return (mo.T @ ao_aaa.reshape(n,-1)).reshape(mo.shape[1], ncas, ncas, ncas)
        paaa = contract(build, 16*(n*ncas+ncas*ncas))
        return _ERIS(self,mo,paaa,hcore)

    def casci(self, mo_coeff, ci0=None, eris=None, verbose=None, envs=None):
        energy, ci = self.fcisolver.kernel(
            eris.h1eff, cp.asnumpy(eris.aaaa), ncas, self.nelecas,
            ci0=ci0, verbose=verbose, ecore=eris.ecore)
        return energy, energy-eris.ecore, ci

    mc.casci = MethodType(casci,mc)
    mc.get_jk = get_jk
    mc.ao2mo = MethodType(ao2mo,mc)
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
