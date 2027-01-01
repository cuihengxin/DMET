"""GPU contractions for real, collinear AIMP densities."""
import os
import numpy as np


def environment_jk(mol, nsur, groups, densities, spin=None, batch_size=None):
    import cupy as cp
    from gpu4pyscf.scf import jk

    batch_size = int(os.getenv("AIMP_BATCH", "8")) if batch_size is None else batch_size
    if len(groups) < nsur or len(densities) < nsur:
        raise ValueError("Missing AIMP environment groups or densities")
    if batch_size < 1:
        raise ValueError("AIMP_BATCH must be positive")
    n = mol.nao
    channels = 1 if spin is None else 2
    j = cp.zeros((n, n), dtype=cp.float64)
    k = cp.zeros((channels, n, n), dtype=cp.float64)
    sites = [(ion, i) for i in range(nsur) for ion in groups[i]]
    for start in range(0, len(sites), batch_size):
        batch = sites[start:start + batch_size]
        combined = mol
        for ion, _ in batch:
            combined = combined + ion
        dm = np.zeros((channels, combined.nao, combined.nao))
        offset = n
        for ion, i in batch:
            block = slice(offset, offset + ion.nao)
            d = densities[i]
            if spin is not None:
                d = spin[i] if spin[i] is not None else (0.5*d, 0.5*d)
            if np.iscomplexobj(d):
                raise TypeError("Complex environment density is unsupported")
            if np.shape(d) != (channels, ion.nao, ion.nao) and not (
                    channels == 1 and np.shape(d) == (ion.nao, ion.nao)):
                raise ValueError("Density shape does not match the ion basis")
            dm[:, block, block] = d
            offset += ion.nao
        if not np.allclose(dm, dm.transpose(0, 2, 1), rtol=0, atol=1e-12):
            raise ValueError("AIMP requires symmetric real environment densities")
        vj, vk = jk.get_jk(combined, cp.asarray(dm), hermi=1)
        j += vj[:, :n, :n].sum(axis=0)
        k += vk[:, :n, :n]
    exchange = cp.asnumpy(k)
    return cp.asnumpy(j), exchange[0] if spin is None else tuple(exchange)


def point_potential(mol, coords, charges):
    """Evaluate the electron/charge potential in Bohr on the device."""
    import cupy as cp
    from gpu4pyscf.gto.int3c1e import int1e_grids

    coords = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
    charges = np.ascontiguousarray(charges, dtype=np.float64).reshape(-1)
    if len(coords) != len(charges):
        raise ValueError("Point charge count does not match coordinates")
    if len(charges) == 0:
        return np.zeros((mol.nao, mol.nao))
    return -cp.asnumpy(int1e_grids(mol, coords, charges=charges))


def enable_gpu_hf(mf):
    """Bind after density_fit builds its wrapper so its auxiliary basis survives."""
    from pyscf import scf

    mf.get_jk = cluster_jk.__get__(mf)

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        fitted = scf.hf.SCF.density_fit(self, auxbasis=auxbasis, with_df=with_df,
                                        only_dfj=only_dfj)
        fitted.get_jk = cluster_jk.__get__(fitted)
        return fitted

    mf.density_fit = density_fit.__get__(mf)


def cluster_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
    """Keep PySCF's AIMP hcore and SCF driver, dispatch the changing density to CUDA."""
    import cupy as cp
    from gpu4pyscf.scf import jk

    if dm is None:
        dm = self.make_rdm1()
    mol = self.mol if mol is None else mol
    fitted = getattr(self, "with_df", None)
    if fitted:
        from gpu4pyscf.df.df import DF
        if getattr(self, "only_dfj", False) or getattr(fitted, "_cderi", None) is not None:
            from pyscf.df.df_jk import _DFHF
            return _DFHF.get_jk(self, mol, dm, hermi, with_j, with_k, omega)
        key = (cp.cuda.runtime.getDevice(), id(mol), repr(fitted.auxbasis),
               mol._atm.tobytes(), mol._bas.tobytes(), mol._env.tobytes())
        if getattr(fitted, "_aimp_df_key", None) != key:
            fitted._aimp_df = DF(mol, auxbasis=fitted.auxbasis)
            fitted._aimp_df_key = key
        df = fitted._aimp_df
        j, k = df.get_jk(cp.asarray(dm), hermi=hermi, with_j=with_j, with_k=with_k,
                         omega=omega)
    else:
        j, k = jk.get_jk(mol, cp.asarray(dm), hermi=hermi, with_j=with_j,
                         with_k=with_k, omega=omega)
    return (None if j is None else cp.asnumpy(j),
            None if k is None else cp.asnumpy(k))

def __getattr__(name):
    """Load legacy solver names only when requested by older scripts."""
    if name in ('df_cas', 'direct_casci', 'one_electron_roots'):
        from embed_sim import cas_gpu
        return getattr(cas_gpu, name)
    if name in ('embedded_eri', 'use_pair_gpu'):
        from embed_sim import eri_gpu
        return getattr(eri_gpu, name)
    if name in ('amfi_blocks', 'soc_eigh'):
        from embed_sim import soc_gpu
        return getattr(soc_gpu, name)
    raise AttributeError(name)
