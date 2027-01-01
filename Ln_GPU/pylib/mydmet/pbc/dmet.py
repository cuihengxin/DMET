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


from pyscf import lib, mcscf
from pyscf.pbc import scf as cpu_pbcscf
from pyscf.ao2mo.incore import _conc_mos
from gpu4pyscf.pbc import scf as pbcscf
from .rohf import ROHF_TYPES
from mydmet import dmet as mol_dmet
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import asarray, sandwich_dot, contract, pack_tril
import numpy as np
import cupy as cp

class DMET(mol_dmet.DMET):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._es_df = True

    def density_fit(self, enabled=True):
        """Select the embedded integral representation (DF by default)."""
        self._es_df = bool(enabled)
        return self

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('low-level SCF = %s', 'ROHF' if isinstance(self.mf, ROHF_TYPES) else 'RHF')
        log.info('orth = %s', self.orth)
        log.info('threshold = %s', self.threshold)
        log.info('nimp = %s', self.nimp)
        log.info('nenv = %s', self.nenv)
        log.info('max_memory %d MB (current use %d MB)',
                 self.max_memory, lib.current_memory()[0])

    def check_low_level(self, mf):
        if isinstance(mf, (pbcscf.KRHF, pbcscf.KUHF, pbcscf.KGHF)):
            raise NotImplementedError('Currently only Gamma-point DMET is supported')
        if not isinstance(mf, (pbcscf.hf.RHF, *ROHF_TYPES)):
            raise NotImplementedError('Currently only RHF and ROHF are supported')
        if mf.exxdiv is not None:
            raise NotImplementedError(f'exxdiv {mf.exxdiv} is not supported in DMET')
        if getattr(mf, 'with_df', None) is not None:
            self.with_df = mf.with_df
        else:
            raise NotImplementedError
        return self

    def casscf_energy_gradient(self, es_cas):
        """Return the analytic fixed-cell energy and gradient in the full-embedding limit."""
        from .gradients import full_embedding_casscf

        return full_embedding_casscf(self, es_cas)

    def correlated_energy_gradient(self, es_cas, *, state=0, method='casscf', external_ac0=False):
        """Return a periodic energy and its analytic fixed-cell nuclear derivative."""
        return self.nuc_grad_method(es_cas).energy_gradient(
            state=state, method=method, external_ac0=external_ac0)

    def nuc_grad_method(self, es_cas):
        """Create an analytic gradient driver for a converged embedded CASSCF."""
        from .gradients import Gradients

        return Gradients(self, es_cas)

    def total_cas(self, es_cas):
        """Reconstruct the embedded CAS in the cell AO basis for CPU periodic AC0."""
        if getattr(self, 'es_mf', None) is not es_cas._scf or not es_cas.converged:
            raise ValueError('Use a converged CAS on this DMET embedding')
        if self.mol.dimension != 3 or not np.allclose(self.mf.kpt, 0, atol=1e-10):
            raise NotImplementedError('total_cas requires a 3D Gamma-point embedding')

        orbitals = self.emb_orb
        core = orbitals[:, self.neo:self.neo + self.ncore]
        embedded = orbitals[:, :self.neo] @ asarray(es_cas.mo_coeff)
        occupied_and_embedded = cp.hstack((core, embedded))
        overlap = self.mf.get_ovlp()
        virtual = orbitals[:, self.neo + self.ncore:]
        if virtual.shape[1]:
            virtual = virtual - occupied_and_embedded @ (
                occupied_and_embedded.T.conj() @ overlap @ virtual
            )
            virtual = virtual @ mol_dmet.lowdin(virtual.T.conj() @ overlap @ virtual)[0]
        coefficients = cp.hstack((occupied_and_embedded, virtual))
        metric = coefficients.T.conj() @ overlap @ coefficients
        if not np.allclose(metric.get(), np.eye(self.mol.nao), atol=1e-7, rtol=0):
            raise ValueError('Reconstructed complete CAS orbitals are not overlap-orthonormal')

        hf_type = cpu_pbcscf.ROHF if self.mol.spin else cpu_pbcscf.RHF
        parent = hf_type(self.mol, exxdiv=None).density_fit()
        parent.max_memory = self.max_memory
        hcore = self.mf.get_hcore().get()
        ovlp = overlap.get()
        parent.get_hcore = lambda *args, **kwargs: hcore
        parent.get_ovlp = lambda *args, **kwargs: ovlp
        self._copy_gamma_df_factors(parent.with_df)

        total = es_cas.copy()
        total._scf = parent
        total.mol = self.mol
        total.ncore = self.ncore + es_cas.ncore
        total.mo_coeff = coefficients.get()
        total.mo_energy = None
        total.mo_occ = None
        total.ci = es_cas.ci
        offset = float(self.e_core + self.e_nuc)
        total.e_tot = es_cas.e_tot + offset
        if isinstance(total, mcscf.addons.StateAverageMCSCFSolver):
            total.fcisolver = es_cas.fcisolver.copy()
            total.fcisolver.e_states = np.asarray(es_cas.e_states) + offset
        if hasattr(total, 'with_df'):
            total.with_df = parent.with_df
        return total

    def _copy_gamma_df_factors(self, backend):
        """Export the same Coulomb factors used to construct the embedding."""
        nao = self.mol.nao
        naux = self.with_df.get_naoaux()
        size = nao * (nao + 1) // 2
        file = lib.H5TmpFile()
        try:
            file['kpts'] = np.zeros((1, 3))
            file['aosym'] = np.bytes_('s2')
            factors = file.create_dataset('j3c/0/0', (naux, size), dtype=np.float64)
            start = 0
            blocksize = max(1, int(self.with_df.get_blksize() * 0.8))
            for block, _, sign in self.with_df.loop_gamma_point(blocksize):
                if sign != 1:
                    raise NotImplementedError('total_cas requires positive Gamma-point DF factors')
                stop = start + len(block)
                factors[start:stop] = pack_tril(block).get()
                start = stop
            if start != naux:
                raise ValueError('Inconsistent number of Gamma-point DF factors')
            file.flush()
        except BaseException:
            file.close()
            raise
        backend._cderi = file.filename
        backend._mydmet_gamma_factors = file

    def get_es_h1e(self, mf=None, core_orb=None, es_orb=None):
        if mf is None: mf = self.mf
        if core_orb is None: core_orb = self.core_orb
        if es_orb is None: es_orb = self.es_orb

        hcore = mf.get_hcore()
        if core_orb.size > 0:
            if isinstance(mf, ROHF_TYPES):
                core_dm = cp.dot(core_orb, core_orb.T)
                core_dm = asarray([core_dm, core_dm])
                veff = mf.get_veff(dm=core_dm)[0]
            else:
                core_dm = cp.dot(core_orb, core_orb.T)*2
                veff = mf.get_veff(dm=core_dm)
            h1e = hcore + veff
        else:
            h1e = hcore
        es_h1e = sandwich_dot(h1e, es_orb)
        return es_h1e.get()

    def get_es_cderi(self, mf=None, es_orb=None):
        if mf is None: mf = self.mf
        if es_orb is None: es_orb = self.es_orb

        with_df = mf.with_df
        naux = with_df.get_naoaux()
        eosym, neo_pair, moij, ijslice = _conc_mos(es_orb.get(), es_orb.get(), compact=True)
        es_cderi = np.zeros([naux, neo_pair])
        blksize = int(with_df.get_blksize() * 0.8)
        q1 = 0
        for cderi_block, buf_cderi, sign in with_df.loop_gamma_point(blksize):
            buf_cderi = sign = None
            nblock = cderi_block.shape[0]
            q0, q1 = q1, q1 + nblock
            tmp = contract('Lij,ip->Lpj', cderi_block, es_orb)
            tmp = contract('Lpj,jq->Lpq', tmp, es_orb)
            if eosym == 's2':
                tmp = pack_tril(tmp)
            else:
                tmp = tmp.reshape(nblock, -1)
            es_cderi[q0:q1] += tmp.get()
            tmp = None
        return es_cderi

LODMET = DMET

class AODMET(mol_dmet.AODMET, DMET):
    pass
