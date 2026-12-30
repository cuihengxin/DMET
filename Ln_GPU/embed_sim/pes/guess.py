# SPDX-License-Identifier: GPL-2.0-only
"""Warm-start embedded CASSCF along a geometry scan.

    from embed_sim.consistency.guess import as_scanner
    scan = as_scanner(dmet0, mc0)
    energy = scan(dmet1)
    mc1 = scan.mc

Build each DMET object first. For custom solvers pass make_mc(dmet), returning
a fresh configured CASSCF object with the same active space and state order.
Use a new scanner for a different system or state specification.
"""
from copy import deepcopy

import numpy as np
from pyscf import gto, mcscf


def _embedding_guess(dmet, mo, ncore, ncas, tol=1e-10):
    basis = dmet.es_orb
    overlap = dmet.mf_or_cas.get_ovlp()
    metric = basis.conj().T @ overlap @ basis
    eig, vec = np.linalg.eigh(metric)
    if eig.min() <= tol:
        raise ValueError("Singular embedding metric")
    x = (vec / np.sqrt(eig)) @ vec.conj().T
    target = x @ basis.conj().T @ overlap @ mo
    u, s, vh = np.linalg.svd(target[:, ncore:ncore + ncas], full_matrices=False)
    if len(s) < ncas or s.min() <= tol:
        raise ValueError("Active space loses rank in the new embedding")
    active = u @ vh

    nemb_core = ncore - dmet.nfo
    if nemb_core < 0 or nemb_core + ncas > basis.shape[1]:
        raise ValueError("Core and active orbitals do not fit in the embedding")
    core = target[:, :ncore]
    core -= active @ (active.conj().T @ core)
    u, s, _ = np.linalg.svd(core, full_matrices=False)
    if nemb_core and (len(s) < nemb_core or s[nemb_core - 1] <= tol):
        raise ValueError("Core space loses rank in the new embedding")
    occupied = np.column_stack((u[:, :nemb_core], active))
    q, _ = np.linalg.qr(occupied, mode="complete")
    return x @ np.column_stack((occupied, q[:, occupied.shape[1]:]))


def _settings(mc):
    solvers = getattr(mc.fcisolver, "fcisolvers", [mc.fcisolver])
    states = tuple((s.spin, s.nroots) for s in solvers)
    return mc.ncas, tuple(mc.nelecas), states, tuple(getattr(mc, "weights", ()))


class CASScanner:
    """Return the CASSCF energy and expose the last converged solver as mc."""

    def __init__(self, dmet, mc, make_mc=None):
        self.make_mc = make_mc
        self.settings = _settings(mc)
        self._save(dmet, mc)

    def _save(self, dmet, mc):
        if not np.all(mc.converged):
            raise RuntimeError("CASSCF did not converge; previous guess retained")
        mo = np.column_stack((dmet.fo_orb, dmet.es_orb @ mc.mo_coeff, dmet.fv_orb))
        self._ci = deepcopy(mc.ci)
        self._mo = mo
        self._mol = dmet.mol.copy()
        self.mc = mc

    def __call__(self, dmet):
        mol = dmet.mol
        if (not gto.same_basis_set(self._mol, mol)
                or not np.array_equal(self._mol.atom_charges(), mol.atom_charges())
                or self._mol.spin != mol.spin or self._mol.nelectron != mol.nelectron):
            raise ValueError("Molecular system changed; create a new scanner")
        ncas, nelec, _, weights = self.settings
        if self.make_mc is not None:
            mc = self.make_mc(dmet)
        elif hasattr(self.mc.fcisolver, "fcisolvers"):
            from embed_sim import sacasscf_mixer
            mc = sacasscf_mixer.sacasscf_mixer(
                dmet.es_mf, ncas, nelec,
                statelis=sacasscf_mixer.read_statelis(self.mc), weights=np.asarray(weights))
        else:
            mc = mcscf.CASSCF(dmet.es_mf, ncas, nelec)
            if weights:
                mc = mc.state_average_(np.asarray(weights))
        if _settings(mc) != self.settings:
            raise ValueError("CAS settings changed; create a new scanner")
        total = mcscf.CASSCF(dmet.mf_or_cas, ncas, nelec)
        mo = mcscf.addons.project_init_guess(total, self._mo)
        guess = _embedding_guess(dmet, mo, total.ncore, ncas)
        mc.kernel(guess, ci0=deepcopy(self._ci))
        self._save(dmet, mc)
        return mc.e_tot


def as_scanner(dmet, mc, make_mc=None):
    """Start from a converged embedded CASSCF. Set custom options via make_mc."""
    return CASScanner(dmet, mc, make_mc)

