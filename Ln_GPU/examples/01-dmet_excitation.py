# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Vertical quartet excitations of [Co(SH)4]2- with GPU DMET and SC-NEVPT2."""
import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / 'AIMP-main')]
from embed_sim import gpu
from embed_sim.dmet_gpu import GPUDFSSDMET


def get_mol(dihedral):
    mol = gto.M(atom = '''
               Co
               S                  1            2.30186590
               S                  1            2.30186590    2            109.47122060
               S                  1            2.30186590    3            109.47122065    2            -120.00000001                  0
               S                  1            2.30186590    4            109.47122060    3            120.00000001                   0
               H                  2            1.30714645    1            109.47121982    4            '''+str(-60-dihedral)+'''      0
               H                  4            1.30714645    1            109.47121982    3            '''+str(60+dihedral)+'''       0
               H                  5            1.30714645    1            109.47121982    4            '''+str(-180+dihedral)+'''     0
               H                  3            1.30714645    1            109.47121982    4            '''+str(60-dihedral)+'''       0
    ''',
    basis='def2svp', spin=3, charge=-2, verbose=4)
    return mol

mol = get_mol(0)

mf = gpu.density_fit(scf.ROHF(mol))
mf.init_guess = 'atom'
mf.level_shift = 0.2
mf.kernel()
if not mf.converged:
    raise RuntimeError('Molecular ROHF did not converge')

imp_idx = mol.search_ao_label(['Co.*', 'S.*'])
mydmet = GPUDFSSDMET(mf, title='CoSH4', imp_idx=imp_idx, with_df=mf.with_df)
mydmet.build(restore_imp=True, save_chk=False)
es_mf = mydmet.es_mf
if not es_mf.converged:
    raise RuntimeError('Embedded ROHF did not converge')
print('DMET orbitals: %d -> %d' % (mol.nao, mydmet.nes))

# Average over all ten quartet roots of the d7 configuration.
ncas, nelecas = 5, 7
mc = gpu.sacasscf_mixer(es_mf, ncas, nelecas, statelis=[0, 0, 0, 10])
mc.kernel(es_mf.mo_coeff)
if not np.all(mc.converged):
    raise RuntimeError('SA-CASSCF did not converge')

e_cas = np.asarray(mc.fcisolver.e_states)
e_corr = gpu.sacasscf_nevpt2(mc, method='SC')
e_pt = e_cas + e_corr

# Keep the CAS root labels and reference each spectrum to its lowest energy.
de_cas = (e_cas - e_cas.min()) * nist.HARTREE2EV
de_pt = (e_pt - e_pt.min()) * nist.HARTREE2EV
print('Quartet vertical excitations (eV)')
print('Root     SA-CASSCF     SC-NEVPT2')
for i, (cas, pt) in enumerate(zip(de_cas, de_pt)):
    print('%4d %13.6f %13.6f' % (i, cas, pt))
