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


def df_cas(mf, ncas, nelecas, *, optimize=False, auxbasis=None):
    """Explicit density fitting. Preserve the embedded one-electron operator."""
    import cupy as cp
    from gpu4pyscf import scf
    from gpu4pyscf.mcscf import DFCASCI, DFCASSCF

    if not mf.converged:
        raise ValueError("Converge SCF before CAS")
    if np.ndim(mf.mo_coeff) != 2:
        raise ValueError("A shared spatial orbital basis is required")
    restricted = scf.hf.RHF(mf.mol)
    restricted.mo_coeff = cp.asarray(mf.mo_coeff)
    restricted.mo_energy = cp.asarray(mf.mo_energy)
    restricted.mo_occ = cp.asarray(mf.mo_occ)
    restricted.get_hcore = lambda mol=None: cp.asarray(mf.get_hcore(mol))
    restricted.energy_nuc = mf.energy_nuc
    solver = DFCASSCF if optimize else DFCASCI
    return solver(restricted, ncas, nelecas, auxbasis=auxbasis)


def embedded_eri(mol, orbitals):
    """Exact real embedded (ij|kl) in PySCF s8 format, one AO pair density at a time."""
    import cupy as cp
    from gpu4pyscf.scf import jk
    from pyscf import ao2mo

    if np.iscomplexobj(orbitals):
        raise TypeError("Complex embedding orbitals require a different ERI symmetry")
    c = cp.asarray(orbitals, dtype=cp.float64)
    n = c.shape[1]
    p, q = cp.tril_indices(n)
    eri = cp.empty((len(p), len(p)))
    opt = jk._VHFOpt(mol).build()
    for row, (i, j) in enumerate(zip(*np.tril_indices(n))):
        d = cp.outer(c[:, i], c[:, j])
        v = jk.get_j(mol, (d+d.T)*0.5, hermi=1, vhfopt=opt)
        eri[row] = (c.T @ v @ c)[p, q]
    return ao2mo.restore(8, cp.asnumpy(eri), n)


def direct_casci(mf, ncas, nelecas):
    from pyscf import mcscf, ao2mo

    solver = mcscf.CASCI(mf, ncas, nelecas)
    def active_integrals(mo_coeff=None):
        coeff = solver.mo_coeff if mo_coeff is None else mo_coeff
        if coeff.shape[1] != ncas:
            coeff = coeff[:, solver.ncore:solver.ncore+ncas]
        return ao2mo.restore(4, embedded_eri(mf.mol, coeff), ncas)
    if use_pair_gpu(ncas):
        solver.get_h2eff = active_integrals
    return solver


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



def one_electron_roots(h1, nroots, ecore=0.0):
    """Exact CAS(1,n) in the single alpha determinant basis."""
    import cupy as cp
    if not 1 <= nroots <= len(h1):
        raise ValueError("Invalid number of one-electron roots")
    energies, vectors = cp.linalg.eigh(cp.asarray(h1))
    return cp.asnumpy(energies[:nroots]) + ecore, cp.asnumpy(vectors[:, :nroots])


def amfi_blocks(packed, density):
    """Contract atom-local SOC integrals in tiles over the first AO."""
    import cupy as cp
    n = len(density)
    dm = cp.asarray(density)
    packed = packed.reshape(3, n, n, -1)
    i, j = cp.indices((n, n))
    hi = cp.maximum(i, j)
    index = hi * (hi + 1) // 2 + cp.minimum(i, j)
    tile = max(1, (128 << 20) // (24 * n**3))
    vj = cp.empty((3, n, n), dtype=cp.result_type(dm, packed.dtype))
    vk = cp.empty_like(vj)
    vk2 = cp.zeros_like(vj)
    for start in range(0, n, tile):
        block = slice(start, start + tile)
        eri = cp.asarray(packed[:, block])[:, :, :, index]
        vj[:, block] = cp.einsum('xijkl,kl->xij', eri, dm)
        vk[:, block] = cp.einsum('xijkl,jk->xil', eri, dm)
        vk2 += cp.einsum('xijkl,li->xkj', eri, dm[:, block])
    return tuple(cp.asnumpy(v) for v in (vj, vk, vk2))


def soc_eigh(matrix):
    import cupy as cp
    values, vectors = cp.linalg.eigh(cp.asarray(matrix))
    return cp.asnumpy(values), cp.asnumpy(vectors)

def use_pair_gpu(norb):
    """Exact pairwise Coulomb builds are expensive for larger spaces."""
    import os
    return os.getenv("AIMP_ERI_DEVICE", "gpu" if norb < 12 else "cpu") == "gpu"
