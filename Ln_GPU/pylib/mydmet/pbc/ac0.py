"""State-resolved DMET–SC-NEVPT2 energies with a periodic AC0 correction."""

from dataclasses import dataclass
from operator import index

import numpy as np
from pyscf import mcscf, mrpt
from pyscf.fci.addons import _unpack_nelec
from pyscf.lib import logger

from mydmet.sacasscf_mixer import read_statelis


@dataclass(frozen=True)
class AC0NEVPT2Result:
    root: int
    multiplicity: int
    embedded_casscf: float
    frozen_energy: float
    nevpt2: float
    ac0_cell: float
    ac0_embedded: float

    @property
    def external_ac0(self):
        return self.ac0_cell - self.ac0_embedded

    @property
    def total_energy(self):
        return self.embedded_casscf + self.frozen_energy + self.nevpt2 + self.external_ac0


def _nevpt2_on_root(mc, root, twice_spin):
    # Use the original SA-CASSCF CI root rather than rediagonalizing CASCI
    # and relying on the ordering of near-degenerate roots.
    electrons = _unpack_nelec(mc.nelecas, twice_spin)
    casci = mcscf.CASCI(mc._scf, mc.ncas, electrons, ncore=mc.ncore)
    casci.fcisolver.spin = twice_spin
    casci.mo_coeff = mc.mo_coeff
    casci.ci = np.array(mc.ci[root], copy=True)
    casci.e_tot = float(mc.e_states[root])
    casci.converged = mc.converged
    solver = mrpt.NEVPT(casci)
    solver.verbose = logger.INFO - 1
    return float(solver.kernel())


def ac0_nevpt2(embedding, es_cas, states=None, *, threads=None, max_memory=None):
    """Evaluate spin-free roots on the same embedded and reconstructed CAS.

    Requires the AC0 implementation in the adjacent dmet_pt2_grad_1212
    checkout on the Python path. No nuclear derivatives are evaluated.
    """
    from embed_sim.ac0 import AC0 as EmbeddedAC0
    from embed_sim.pbc.ac0 import AC0 as PeriodicAC0

    statelis = read_statelis(es_cas)
    root_spins = np.repeat(np.arange(len(statelis)), statelis)
    energies = np.asarray(es_cas.e_states)
    roots = list(range(len(root_spins))) if states is None else [index(root) for root in states]
    if any(root < 0 or root >= len(root_spins) for root in roots):
        raise IndexError('AC0-NEVPT2 root index outside the embedded state average')
    if not roots:
        return []
    if energies.shape != root_spins.shape or not np.isfinite(energies).all():
        raise ValueError('Expected one finite uncorrected CASSCF energy per root')
    ground = int(np.argmin(energies))
    total_cas = embedding.total_cas(es_cas)
    frozen = float(embedding.e_core + embedding.e_nuc)
    results = []
    try:
        for root in roots:
            common = dict(state=root, excited=root != ground, threads=threads, max_memory=max_memory)
            periodic = PeriodicAC0(total_cas, exxdiv=None, **common).run()
            cell_ref, cell_corr = periodic.e_ref, periodic.e_corr
            del periodic
            embedded = EmbeddedAC0(es_cas, **common).run()
            emb_ref, emb_corr = embedded.e_ref, embedded.e_corr
            del embedded
            if not np.isclose(cell_ref - emb_ref, frozen, atol=1e-6, rtol=0):
                raise ValueError('Cell and embedded AC0 references do not differ by the frozen energy')
            results.append(AC0NEVPT2Result(
                root, int(root_spins[root]) + 1, float(energies[root]), frozen,
                _nevpt2_on_root(es_cas, root, int(root_spins[root])),
                cell_corr, emb_corr,
            ))
    finally:
        total_cas._scf.with_df._mydmet_gamma_factors.close()
    return results
