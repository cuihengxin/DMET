"""Analytic fixed-cell nuclear contractions for real Gamma-point GDF."""

from dataclasses import dataclass

import cupy as cp
import numpy as np
from gpu4pyscf.gto.mole import SortedCell
from gpu4pyscf.pbc.df import GDF
from gpu4pyscf.pbc.df.grad.krhf import _get_ejk_derivatives, get_pp_loc
from gpu4pyscf.pbc.df.grad.kuhf import _get_ejk_derivatives as _get_spin_ejk_derivatives
from gpu4pyscf.pbc.df.int3c2e import SRInt3c2eOpt
from gpu4pyscf.pbc.df.rsdf_builder import _guess_omega
from gpu4pyscf.pbc.dft import multigrid, multigrid_v3
from gpu4pyscf.pbc.grad.pp import ppnl_derivatives
from gpu4pyscf.pbc.grad.rhf import GradientsBase, ewald_derivatives
from gpu4pyscf.pbc.gto import int1e
from gpu4pyscf.pbc.scf.hf import ALLOWED_FFT_MESH_SIZE
from pyscf import mcscf


class GammaGDFDerivatives:
    """Contract periodic integral derivatives with real AO Lagrangian densities."""

    def __init__(self, mf):
        cell = mf.cell
        if (cell.dimension != 3 or cell.cart or mf.exxdiv is not None
                or not np.allclose(mf.kpt, 0, atol=1e-10, rtol=0)):
            raise NotImplementedError('Use 3D spherical Gamma-point GDF with exxdiv=None')
        if not isinstance(mf.with_df, GDF) or getattr(mf, 'rsjk', None) is not None:
            raise NotImplementedError('The energy and derivatives must use the same GDF backend')
        if getattr(mf, 'with_x2c', None) or getattr(mf, 'disp', None) or len(cell._ecpbas):
            raise NotImplementedError('X2C, dispersion and ECP derivatives are unavailable here')
        if any(cell.atom_symbol(i) not in cell._pseudo for i in range(cell.natm)):
            raise NotImplementedError('This implementation requires GTH pseudopotentials on all atoms')
        self.cell = cell
        self.mf = mf
        self._intopt = None

    def _density(self, density):
        density = cp.asarray(density)
        if (density.shape != (self.cell.nao, self.cell.nao)
                or cp.iscomplexobj(density) or not bool(cp.isfinite(density).all())):
            raise ValueError('Expected a finite real AO density matrix')
        return cp.asarray((density + density.T) * 0.5, dtype=cp.float64)

    def overlap(self, density):
        """Return the positive derivative contraction Tr[dS D]."""
        return int1e.ovlp_derivatives(self.cell, self._density(density))[:-3]

    def hcore(self, density):
        """Return Tr[dh D], including movement of GTH projector centers."""
        cell = self.cell
        density = self._density(density)
        ni = self.mf._numint
        if isinstance(ni, multigrid_v3.MultiGridNumInt):
            grad = (ni.energy_derivatives('HF', density, spin=0, with_j=False, with_nuc=True)
                    + int1e.kin_derivatives(cell, density))[:-3]
        elif isinstance(ni, multigrid.MultiGridNumIntBase) or np.prod(cell.mesh) < ALLOWED_FFT_MESH_SIZE:
            from gpu4pyscf.pbc.grad.krhf import get_nuc_fftdf

            grad = get_nuc_fftdf(GradientsBase(self.mf), cell, density, np.zeros((1, 3)))[:-3]
        else:
            grad = (get_pp_loc(cell, density) + int1e.kin_derivatives(cell, density))[:-3]
        return grad + ppnl_derivatives(cell, density)[:-3]

    def two_electron(self, density, *, j_factor=1., k_factor=1.):
        """Differentiate the Coulomb and exchange energy for a scalar or spin density."""
        density = cp.asarray(density)
        if density.ndim == 3 and len(density) == 2:
            density = cp.stack([self._density(channel) for channel in density])
        else:
            density = self._density(density)
        df = self.mf.with_df
        if self._intopt is None:
            if df.auxcell is None:
                df.build()
            opt = SRInt3c2eOpt(self.cell, df.auxcell, _guess_omega(self.cell), None)
            opt.cell = SortedCell.from_cell(self.cell, decontract=True, diffuse_cutoff=0.25)
            opt.build(separate_dd=True)
            self._intopt = opt
        contract = _get_spin_ejk_derivatives if density.ndim == 3 else _get_ejk_derivatives
        return contract(
            self._intopt, density, hermi=1, j_factor=j_factor, k_factor=k_factor,
            exxdiv=None, omega=0, linear_dep_threshold=df.linear_dep_threshold,
        )[:-3]

    def pair_density(self, orbitals, weights):
        """Differentiate 1/2 sum[pqrs] weights[pqrs] (pq|rs) in a fixed MO basis."""
        orbitals = np.asarray(orbitals)
        n = orbitals.shape[1]
        weights = np.asarray(weights)
        if weights.shape != (n, n, n, n) or np.iscomplexobj(weights):
            raise ValueError('Expected a real two-particle weight in the given MO basis')
        # Symmetric AO pairs span the real Gamma-point Coulomb tensor.
        pairs = np.tril_indices(n)
        weights = (weights + weights.swapaxes(0, 1)) * 0.5
        weights = (weights + weights.swapaxes(2, 3)) * 0.5
        packed = weights[pairs[0][:, None], pairs[1][:, None], pairs[0], pairs[1]]
        values, vectors = np.linalg.eigh((packed + packed.T) * 0.5)
        result = np.zeros((self.cell.natm, 3))
        orbitals = cp.asarray(orbitals)
        roundoff = np.finfo(float).eps * max(1., abs(values[-1]), abs(values[0]))
        for value, vector in zip(values, vectors.T):
            if abs(value) < roundoff:
                continue
            density = np.empty((n, n))
            # Mirroring restores both off-diagonal pair permutations.
            density[pairs] = vector
            density[pairs[::-1]] = vector
            result += value * self.two_electron(orbitals @ cp.asarray(density) @ orbitals.T, k_factor=0)
        return result


@dataclass(frozen=True)
class EnergyGradient:
    energy: float
    gradient: np.ndarray

    @property
    def force(self):
        return -self.gradient


class Gradients:
    """Fixed-cell nuclear gradient driver for a periodic DMET reference."""

    def __init__(self, embedding, es_cas):
        self.base = embedding
        self.es_cas = es_cas

    def energy_gradient(self, *, state=0, method='casscf', external_ac0=False):
        from ._embedded_response import energy_gradient

        return energy_gradient(
            self.base, self.es_cas, state=state, method=method,
            external_ac0=external_ac0)

    def kernel(self, *, state=0, method='casscf', external_ac0=False):
        """Return the analytic nuclear gradient in Hartree/Bohr."""
        return self.energy_gradient(
            state=state, method=method, external_ac0=external_ac0).gradient


def full_embedding_casscf(embedding, es_cas):
    """Analytic energy/gradient in the full-embedding stationary CASSCF limit."""
    if (getattr(embedding, 'es_mf', None) is not es_cas._scf
            or not es_cas.converged or not hasattr(es_cas, 'uniq_var_indices')):
        raise ValueError('Expected a converged CASSCF on the supplied embedding')
    if embedding.neo != embedding.mol.nao or embedding.ncore or embedding.nvir:
        raise NotImplementedError('Finite-embedding orbital and bath response is not implemented')
    if (isinstance(es_cas, mcscf.addons.StateAverageMCSCFSolver)
            or es_cas.fcisolver.nroots != 1 or es_cas.frozen is not None):
        raise NotImplementedError('This limit requires single-state CASSCF with optimized orbitals')

    mf = embedding.mf
    derivatives = GammaGDFDerivatives(mf)
    nc, na = es_cas.ncore, es_cas.ncas
    coefficients = embedding.emb_orb @ cp.asarray(es_cas.mo_coeff)
    active = coefficients[:, nc:nc+na]
    core = coefficients[:, :nc]
    d1, d2 = es_cas.fcisolver.make_rdm12(es_cas.ci, na, es_cas.nelecas)
    cumulant = d2 - np.einsum('pq,rs->pqrs', d1, d1) + .5*np.einsum('ps,rq->pqrs', d1, d1)
    cumulant = (cumulant + cumulant.swapaxes(0, 1)) * .5
    cumulant = (cumulant + cumulant.swapaxes(2, 3)) * .5
    cumulant = (cumulant + cumulant.transpose(2, 3, 0, 1)) * .5
    density = 2 * core @ core.T + active @ cp.asarray(d1) @ active.T
    j, k = mf.get_jk(dm=density)
    fock = mf.get_hcore() + j - .5*k

    # Half the orbital derivative of the active cumulant energy.
    orbital_source = cp.zeros_like(active)
    cumulant_gpu = cp.asarray(cumulant)
    df = mf.with_df
    blocksize = max(1, int(.8*df.get_blksize()))
    for factors, _, sign in df.loop_gamma_point(blocksize):
        if sign != 1:
            raise NotImplementedError('Signed GDF factors are unsupported')
        mixed = factors @ active
        act = active.T @ mixed
        source = cp.einsum('pqrs,Lrs->Lpq', cumulant_gpu, act, optimize=True)
        orbital_source += cp.einsum('Lxq,Lpq->xp', mixed, source, optimize=True)
    weighted = coefficients @ (coefficients.T @ (fock @ density + orbital_source @ active.T))
    gradient = (
        derivatives.hcore(density) + derivatives.two_electron(density)
        + derivatives.pair_density(active.get(), cumulant)
        - derivatives.overlap(weighted) + ewald_derivatives(mf.cell)[:-3]
    )
    return EnergyGradient(float(es_cas.e_tot + embedding.e_nuc), gradient)


def hartree_fock_energy_gradient(mf):
    """Analytic fixed-cell Gamma GDF HF energy and gradient, including ROHF."""
    from gpu4pyscf.pbc.scf import hf
    from .rohf import ROHF_TYPES

    if not isinstance(mf, hf.RHF) or hasattr(mf, 'xc') or not mf.converged:
        raise ValueError('A converged periodic RHF or ROHF reference is required')
    derivative = GammaGDFDerivatives(mf)
    density = mf.make_rdm1()
    if isinstance(mf, ROHF_TYPES):
        alpha, beta = density
        total = alpha + beta
        electron = derivative.two_electron(density)
        fock = mf.get_fock(dm=density)
        # PySCF's ROHF overlap Lagrange multiplier uses the two actual
        # spin Focks in their occupied subspaces.
        occupied_a = mf.mo_coeff[:, mf.mo_occ > 0]
        occupied_b = mf.mo_coeff[:, mf.mo_occ == 2]
        da = occupied_a @ occupied_a.T
        db = occupied_b @ occupied_b.T
        weighted = da @ fock.focka @ da + db @ fock.fockb @ db
    else:
        total = density
        electron = derivative.two_electron(total)
        weighted = (mf.mo_coeff * (mf.mo_occ * mf.mo_energy)) @ mf.mo_coeff.T
    gradient = (
        derivative.hcore(total) + electron
        - derivative.overlap(weighted) + ewald_derivatives(mf.cell)[:-3]
    )
    return EnergyGradient(float(mf.e_tot), gradient)
