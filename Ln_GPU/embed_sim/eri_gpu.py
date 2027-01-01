"""Exact two-electron integrals in the embedding basis."""
import os
import numpy as np


def use_pair_gpu(norb):
    """Exact pairwise Coulomb builds are expensive for larger spaces."""
    return os.getenv("AIMP_ERI_DEVICE", "gpu" if norb < 12 else "cpu") == "gpu"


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
