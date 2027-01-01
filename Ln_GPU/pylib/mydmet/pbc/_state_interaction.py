"""Spin-reduced transition densities and SI Hamiltonian assembly."""

from itertools import product

import numpy as np
from pyscf import lib
from pyscf.fci import cistring
from pyscf.fci.addons import _unpack_nelec
from sympy.physics.wigner import wigner_3j

from mydmet.sacasscf_mixer import read_statelis


def _spin_raise_density(bra, ket, norb, nelec):
    """Transition density for creating an alpha and destroying a beta electron."""
    na, nb = nelec
    alpha = cistring.gen_des_str_index(range(norb), na + 1)
    beta = cistring.gen_des_str_index(range(norb), nb)
    shape = (ket.shape[0], bra.shape[1], norb)
    bra_removed = np.zeros(shape)
    ket_removed = np.zeros(shape)
    for source, row in enumerate(alpha):
        for _, orbital, target, sign in row:
            bra_removed[target, :, orbital] += sign * bra[source, :]
    for source, row in enumerate(beta):
        for _, orbital, target, sign in row:
            ket_removed[:, target, orbital] += sign * ket[:, source]
    return lib.einsum('abp,abq->pq', bra_removed, ket_removed)


class StateInteraction:
    """Assemble spin-orbit matrix elements from active-space SOC components."""

    def __init__(self, title, mc, *, save_mag=True, save_Hmat=False):
        self.title = title
        self.mc = mc
        self.save_mag = save_mag
        self.save_Hmat = save_Hmat
        self.statelis = read_statelis(mc)
        self.Slis = np.flatnonzero(self.statelis)
        root_offsets = np.r_[0, np.cumsum(self.statelis)]
        self.casscf_state_idx = [
            np.arange(start, stop) for start, stop in zip(root_offsets[:-1], root_offsets[1:])
        ]
        self._state_offsets = np.r_[0, np.cumsum(self.statelis * np.arange(1, len(self.statelis)+1))]
        self.nstates = int(self._state_offsets[-1])
        self.SOC_Hamiltonian = np.zeros((self.nstates, self.nstates), dtype=complex)

    def state_idx(self, spin, ms=None):
        start = self._state_offsets[spin]
        if ms is None:
            return np.arange(start, self._state_offsets[spin+1])
        count = self.statelis[spin]
        start += ((ms + spin) // 2) * count
        return np.arange(start, start + count)

    def calc_Y(self):
        mc = self.mc
        nroots = sum(self.statelis)
        reduced = np.zeros((3, nroots, nroots), dtype=complex)
        for s1, s2 in product(map(int, self.Slis), repeat=2):
            delta = (s2 - s1) // 2
            if abs(s2 - s1) > 2:
                continue
            weight = float(wigner_3j(s2/2, 1, s1/2, -s2/2, delta, s1/2))
            if abs(weight) < 1e-8:
                continue
            for i, j in product(self.casscf_state_idx[s1], self.casscf_state_idx[s2]):
                if delta == 0:
                    mc.fcisolver.spin = s1
                    nelec = _unpack_nelec(mc.nelecas, s1)
                    dm_a, dm_b = mc.fcisolver.trans_rdm1s(mc.ci[j], mc.ci[i], mc.ncas, nelec)
                    density = (dm_a - dm_b) / 2
                elif delta == 1:
                    nelec = _unpack_nelec(mc.nelecas, s1)
                    density = -_spin_raise_density(mc.ci[j], mc.ci[i], mc.ncas, nelec) / np.sqrt(2)
                else:
                    nelec = _unpack_nelec(mc.nelecas, s2)
                    density = _spin_raise_density(mc.ci[i], mc.ci[j], mc.ncas, nelec).conj().T / np.sqrt(2)
                reduced[:, i, j] = lib.einsum('xij,ij->x', self.z, density) / weight
        self.Y = reduced

    def calc_h(self):
        energies = np.asarray(self.mc.e_states)
        for s1, s2 in product(map(int, self.Slis), repeat=2):
            roots = np.ix_(self.casscf_state_idx[s1], self.casscf_state_idx[s2])
            for m1, m2 in product(range(-s1, s1+1, 2), range(-s2, s2+1, 2)):
                if abs(m2 - m1) > 2:
                    continue
                delta = (m2 - m1) // 2
                phase = (-1.0)**(delta + (s2-m2)//2)
                weight = float(wigner_3j(s2/2, 1, s1/2, -m2/2, delta, m1/2))
                block = phase * weight * self.Y[1-delta][roots]
                if s1 == s2 and m1 == m2:
                    block += np.diag(energies[self.casscf_state_idx[s1]])
                self.SOC_Hamiltonian[np.ix_(self.state_idx(s1, m1), self.state_idx(s2, m2))] = block
        if self.save_Hmat:
            np.savetxt('myHmat', self.SOC_Hamiltonian)
