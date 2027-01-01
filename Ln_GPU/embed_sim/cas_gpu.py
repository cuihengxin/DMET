"""GPU active-space solvers for molecular and embedded references."""
import numpy as np

from .eri_gpu import embedded_eri, use_pair_gpu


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
    if not mf.mol.nbas:
        overlap = cp.asarray(mf.get_ovlp())
        restricted.get_ovlp = lambda *args: overlap
    restricted.energy_nuc = mf.energy_nuc
    solver = DFCASSCF if optimize else DFCASCI
    return solver(restricted, ncas, nelecas, auxbasis=auxbasis)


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


def one_electron_roots(h1, nroots, ecore=0.0):
    """Exact CAS(1,n) in the single alpha determinant basis."""
    import cupy as cp
    if not 1 <= nroots <= len(h1):
        raise ValueError("Invalid number of one-electron roots")
    energies, vectors = cp.linalg.eigh(cp.asarray(h1))
    return cp.asnumpy(energies[:nroots]) + ecore, cp.asnumpy(vectors[:, :nroots])
