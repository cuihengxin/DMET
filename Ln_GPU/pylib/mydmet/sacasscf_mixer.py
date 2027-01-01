"""Spin-mixed SA-CASSCF and root-specific SC-NEVPT2 for an embedding."""

from math import comb

import numpy as np
from pyscf import fci, mcscf, mrpt
from pyscf.fci.addons import _unpack_nelec
from pyscf.lib import logger
from pyscf.mcscf.addons import StateAverageMixFCISolver
from pyscf.mcscf.df import _DFCAS


def sacasscf_mixer(mf, ncas, nelec, statelis=None, weights=None, fix_spin_shift=0.5):
    """Build a state average in order of increasing spin multiplicity."""
    mc = mcscf.CASSCF(mf, ncas, nelec)
    if statelis is None:
        electrons = int(np.sum(nelec))
        max_spin = min(electrons, 2*ncas - electrons)
        statelis = np.zeros(max_spin + 1, dtype=int)
        for twice_spin in range(electrons % 2, max_spin + 1, 2):
            alpha = (electrons + twice_spin) // 2
            beta = electrons - alpha
            nroots = comb(ncas, alpha) * comb(ncas, beta)
            if beta > 0 and alpha < ncas:
                nroots -= comb(ncas, alpha + 1) * comb(ncas, beta - 1)
            statelis[twice_spin] = nroots

    solvers = []
    for twice_spin, nroots in enumerate(statelis):
        if nroots:
            solver = fci.direct_spin1.FCI(mf)
            solver.spin = twice_spin
            solver.nroots = int(nroots)
            spin = twice_spin / 2
            solvers.append(fci.addons.fix_spin(solver, ss=spin*(spin+1), shift=fix_spin_shift))
            logger.info(mc, '%d roots with multiplicity %d', nroots, twice_spin + 1)
    if not solvers:
        raise ValueError('Select at least one spin-free root')
    if weights is None:
        total = sum(solver.nroots for solver in solvers)
        weights = np.full(total, 1 / total)
    return mcscf.state_average_mix_(mc, solvers, weights)


def read_statelis(mc):
    """Return the number of roots indexed by twice the total spin."""
    if not isinstance(mc.fcisolver, StateAverageMixFCISolver):
        raise TypeError('Expected a spin-mixed state-average FCI solver')
    solvers = mc.fcisolver.fcisolvers
    spins = [solver.spin for solver in solvers]
    if sorted(set(spins)) != spins:
        raise ValueError('Expected one FCI solver per spin, in increasing spin order')
    statelis = np.zeros(max(spins) + 1, dtype=int)
    statelis[spins] = [solver.nroots for solver in solvers]
    return statelis


def sacasscf_nevpt2(mc):
    """Return SC-NEVPT2 shifts in the order of the state-averaged roots."""
    statelis = read_statelis(mc)
    if isinstance(mc, _DFCAS):
        raise NotImplementedError('This SC-NEVPT2 driver requires in-core embedded ERIs')

    shifts = []
    for twice_spin in np.flatnonzero(statelis):
        casci = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
        casci.nelecas = _unpack_nelec(mc.nelecas, int(twice_spin))
        casci.fcisolver.spin = int(twice_spin)
        spin = twice_spin / 2
        casci.fix_spin_(shift=0.5, ss=spin*(spin+1))
        casci.fcisolver.nroots = int(statelis[twice_spin])
        casci.kernel(mc.mo_coeff)
        for root in range(casci.fcisolver.nroots):
            solver = mrpt.NEVPT(casci, root=root)
            # Embedded dummy molecules have no atomic AO labels for localization.
            solver.verbose = logger.INFO - 1
            shifts.append(solver.kernel())
    return np.asarray(shifts)
