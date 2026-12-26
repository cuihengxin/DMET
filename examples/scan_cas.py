#!/usr/bin/env python
# SPDX-License-Identifier: GPL-2.0-only
"""Match DMET baths before scanning the middle bond of a linear H4 chain.

Run from the DMET directory with PYTHONPATH=. python examples/scan_cas.py
"""

from pyscf import gto, scf, mcscf
from embed_sim import ssdmet
from embed_sim.pes.consistent_es import match_es_occ_vir
from embed_sim.pes.guess import as_scanner


def build_dmet(r, threshold):
    mol = gto.M(atom=[('H', (0, 0, z)) for z in (0, .8, .8+r, 1.6+r)],
                basis='6-31g', verbose=3)
    mf = scf.RHF(mol).run()
    d = ssdmet.SSDMET(mf, imp_idx=[0,1], threshold=threshold,
                      es_natorb=False, verbose=0)
    d.build(save_chk=False)
    return d


# Use different cutoffs to demonstrate bath promotion over a short scan.
distances = [1.20, 1.22, 1.24]
points = [build_dmet(r, cutoff) for r, cutoff in zip(distances, [1e-10, .1, .1])]
print('Embedding sizes before matching:', [int(d.nes) for d in points])

# Either side can grow. Match the largest reference to each smaller space
# before computing the first CASSCF wavefunction.
ref = points[0]
for d in points[1:]:
    match_es_occ_vir(ref, d, verbose=False)
print('Embedding sizes after matching:', [int(d.nes) for d in points])

mc = mcscf.CASSCF(ref.es_mf, 2, 2).run()
scan = as_scanner(ref, mc)
print('R (Angstrom)    E(CAS) + E(frozen) (Eh)')
print('%8.2f        %16.10f' % (distances[0], mc.e_tot + ref.fo_ene))
for r, d in zip(distances[1:], points[1:]):
    energy = scan(d) + d.fo_ene
    print('%8.2f        %16.10f' % (r, energy))
