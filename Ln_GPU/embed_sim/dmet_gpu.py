"""GPU projection of molecular DF integrals for single-shot DMET."""
import os
import tempfile

import h5py
import numpy as np
from pyscf import lib
from pyscf.lib import logger

from .df import DFSSDMET
from .gpu import attach_df_jk
from .packed_df import release


def _incore(shape):
    # Reserve host memory for the subsequent CAS and PT2 calculations.
    avail = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    mem = int(os.getenv('SLURM_MEM_PER_NODE') or 0)
    if mem:
        avail = min(avail, (mem - lib.current_memory()[0]) * 2**20)
    if 8 * np.prod(shape) <= .35 * avail:
        try:
            return np.empty(shape, dtype=np.float64)
        except MemoryError:
            pass
    return None


def _transform_block(eri1, es_orb):
    """Project one auxiliary block and return its packed lower triangle."""
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import contract, pack_tril, unpack_tril

    lij = unpack_tril(cp.asarray(eri1, order='C'))
    lpj = contract('Lij,ip->Lpj', lij, es_orb)
    del lij
    lpq = contract('Lpj,jq->Lpq', lpj, es_orb)
    del lpj
    return pack_tril(lpq)


def make_es_cderi(title, es_orb, with_df, blksize):
    """Transform the ROHF factors to the embedding basis, L[P] -> C.T L[P] C."""
    import cupy as cp

    if es_orb.dtype != np.float64:
        raise TypeError('GPU DMET requires real FP64 orbitals')
    nao, nes = es_orb.shape
    naux = with_df.get_naoaux()
    shape = (naux, nes*(nes+1)//2)
    es_cderi = _incore(shape)
    es_orb = cp.asarray(es_orb, order='C')

    erifile = title + '_es_cderi.h5'
    # Keep the previous checkpoint valid if the projection runs out of memory.
    with tempfile.TemporaryDirectory(dir=os.path.dirname(erifile) or '.') as tmp:
        tmpfile = os.path.join(tmp, 'cderi.h5')
        with h5py.File(tmpfile, 'w') as feri:
            j3c = feri.create_dataset('j3c/0', shape, dtype='f8')
            p1 = 0
            for eri1 in with_df.loop(blksize=blksize):
                if eri1.shape[1] != nao*(nao+1)//2:
                    raise ValueError('Inconsistent cluster AO and DF dimensions')
                p0, p1 = p1, p1 + len(eri1)
                buf = _transform_block(eri1, es_orb)
                if es_cderi is None:
                    j3c[p0:p1] = buf.get()
                else:
                    buf.get(out=es_cderi[p0:p1])
                    j3c[p0:p1] = es_cderi[p0:p1]
                del buf
            if p1 != naux:
                raise ValueError('Incomplete embedded DF factors')
        os.replace(tmpfile, erifile)
    return erifile if es_cderi is None else es_cderi


class GPUDFSSDMET(DFSSDMET):
    def make_es_cderi(self):
        import cupy as cp

        release(self.with_df)
        nao, nes = self.es_orb.shape
        mem_free = cp.cuda.runtime.memGetInfo()[0]
        mem_per_aux = 8 * (2*nao**2 + nao*nes + 2*nes**2)
        blksize = min(128, max(1, mem_free // (2*mem_per_aux)))
        while True:
            try:
                return make_es_cderi(self.title, self.es_orb, self.with_df, blksize)
            except cp.cuda.memory.OutOfMemoryError:
                if blksize == 1:
                    raise
            blksize //= 2
            cp.get_default_memory_pool().free_all_blocks()
            self.log.warn('Retry DF projection with blksize = %d', blksize)

    def configure_embedded_scf(self, es_mf):
        es_mf.conv_tol = self.mf_or_cas.conv_tol
        es_mf.conv_tol_grad = self.mf_or_cas.conv_tol_grad
        es_mf._gpu_dmet = True

        # A restored DMET checkpoint supplies the integral filename.
        if isinstance(self.es_cderi, (str, os.PathLike)):
            with h5py.File(self.es_cderi, 'r') as feri:
                j3c = feri['j3c/0']
                if len(feri['j3c']) == 1 and j3c.shape[1] == self.nes*(self.nes+1)//2:
                    buf = _incore(j3c.shape)
                    if buf is not None:
                        j3c.read_direct(buf)
                        self.es_cderi = es_mf.with_df._cderi = buf
        self.log.info('Embedded DF storage: %s', type(self.es_cderi).__name__)
        attach_df_jk(es_mf, self.nes)


def optimize_one_electron(mc, mo):
    """Equal weights over every CAS(1,m) root give Tr(h_active)/m.

    Use the exact ensemble energy for line searches. GPU4PySCF's diagonal
    orbital steps can diverge for the near-degenerate embedded Ce states.
    """
    import cupy as cp
    from scipy.linalg import expm, expm_frechet
    from scipy.optimize import minimize, root

    nmo = mo.shape[1]
    ncore, ncas = mc.ncore, mc.ncas
    nocc = ncore + ncas
    mo_occ = np.repeat([2., 1./ncas, 0.], [ncore, ncas, nmo-nocc])
    i, j = np.where(mo_occ[:, None] > mo_occ[None, :])
    mo0 = cp.asarray(mo)
    if len(i) == 0:
        return mo0
    hcore = mc.get_hcore()

    def make_dm(mo_coeff):
        mo_core = mo_coeff[:, :ncore]
        mo_cas = mo_coeff[:, ncore:nocc]
        return mo_core @ mo_core.T, mo_cas @ mo_cas.T / ncas

    def get_veff(dm):
        vj, vk = mc.get_jk(mc.mol, dm)
        return 2*vj - vk

    # dm_core is the one-spin density. The single active electron has no self JK.
    dm_core0, dm_cas0 = make_dm(mo0)
    fock_cas0 = hcore + get_veff(dm_core0)
    fock_core0 = fock_cas0 + .5*get_veff(dm_cas0)
    mo_energy = cp.asnumpy(cp.diag(mo0.T @ fock_cas0 @ mo0))
    hdiag = 2*(mo_occ[i]-mo_occ[j])*(mo_energy[j]-mo_energy[i])
    scale = 1 / np.sqrt(np.maximum(hdiag, .05))

    def rotation(x):
        kappa = np.zeros((nmo, nmo))
        kappa[i, j] = x*scale
        return kappa - kappa.T

    def objective(x):
        kappa = rotation(x)
        mo_coeff = mo0 @ cp.asarray(expm(kappa))
        dm_core, dm_cas = make_dm(mo_coeff)

        # Evaluate E(x) - E(0) directly to avoid subtracting large core energies.
        dm_core -= dm_core0
        dm_cas -= dm_cas0
        vhf = get_veff(dm_core)
        fock_cas = fock_cas0 + vhf
        fock_core = fock_core0 + vhf + .5*get_veff(dm_cas)
        de = cp.sum(dm_core*(2*fock_core0 + vhf)) + cp.sum(dm_cas*fock_cas)

        # Chain rule through the exponential of the orbital rotation generator.
        g_orb = cp.zeros_like(mo_coeff)
        g_orb[:, :ncore] = 4*(fock_core @ mo_coeff[:, :ncore])
        g_orb[:, ncore:nocc] = (2./ncas)*(fock_cas @ mo_coeff[:, ncore:nocc])
        grad = expm_frechet(kappa.T, cp.asnumpy(mo0.T @ g_orb), compute_expm=False)
        return float(de), (grad[i, j] - grad[j, i])*scale

    result = minimize(objective, np.zeros(len(i)), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=mc.max_cycle_macro, ftol=0., maxcor=35,
                                   gtol=0., maxls=30))
    logger.info(mc, 'DMET CAS orbital steps %d: %s', result.nit, result.message)
    x = result.x
    # Close to a stationary point the line search can lose precision.
    # Refine the gradient only locally; the regular CAS kernel checks convergence.
    if mc.conv_tol_grad*.25 < np.max(abs(result.jac/scale)) < 1e-3:
        refined = root(lambda v: objective(v)[1], x, method='krylov',
                       options=dict(fatol=mc.conv_tol_grad*.1, maxiter=8))
        if np.linalg.norm(refined.fun) < np.linalg.norm(result.jac):
            x = refined.x
    return mo0 @ cp.asarray(expm(rotation(x)))
