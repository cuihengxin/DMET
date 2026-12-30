# -*- coding: utf-8 -*-
"""
Created on Wed Oct 15 18:48:15 2025
Updated on Thu June 11 19:08:53 2026 (version 2.0)
@author: Songqi Cao
"""

import numpy
from functools import reduce
from pyscf.mcscf.mc1step import CASSCF
from pyscf.fci.direct_spin1 import FCI
from pyscf import ao2mo
from pyscf.lib import logger

def make_cahf_rdm12(norb_cas, nele_cas, nspin):
    n_shell = len(norb_cas)
    ncas = [sum(norb_cas[:i]) for i in range(n_shell+1)]
    orb_lst = [[j for j in range(ncas[i], ncas[i+1])] for i in range(n_shell)]
    ms, ncas = [(nele_cas[i]+nspin[i])/(2*nele_cas[i]) for i in range(n_shell)], ncas[-1]
    casdm1, casdm2 = numpy.zeros((ncas, ncas)), numpy.zeros((ncas, ncas, ncas, ncas))
    casdm1_a, casdm1_b= numpy.zeros((ncas, ncas)), numpy.zeros((ncas, ncas))
    for k in range(n_shell):
        # Summation over shells
        alpha, ncas = nele_cas[k]/norb_cas[k], norb_cas[k]
        nka, nkb = nele_cas[k]*ms[k], nele_cas[k]*(1-ms[k])
        for i in orb_lst[k]:
            # Summation over orbitals in shell K
            casdm1[i,i] += alpha
            casdm1_a[i,i] += alpha*ms[k]
            casdm1_b[i,i] += alpha*(1-ms[k])
            for l in range(n_shell):
                # Summation over shells
                if l==k:
                    # The same shell: iiii-type is concerned
                    casdm2[i,i,i,i] = 2*nka*nkb/(norb_cas[k]**2)
                    if ncas-1 == 0: continue
                    d1 = (nka*(nka-1)+nkb*(nkb-1))/(ncas*(ncas-1))
                    d2 = (ncas-nka)*(ncas-nkb)/((ncas*(ncas-1))**2)
                    d2 = d2*2*nka*nkb + d1
                    for j in orb_lst[l]:
                        if j==i: continue
                        # Summation over orbitals in shell l
                        casdm2[i,i,j,j] = d2
                        casdm2[i,j,j,i] = -d1
                else:
                    nla, nlb = nele_cas[l]*ms[l], nele_cas[l]*(1-ms[l])
                    d1 = (nka*nla+nkb*nlb)/(ncas*norb_cas[l])
                    d2 = alpha*nele_cas[l]/norb_cas[l]
                    for j in orb_lst[l]:
                        casdm2[i,i,j,j] = d2
                        casdm2[i,j,j,i] = -d1
    return casdm1, casdm2, casdm1_a, casdm1_b

def pad_with_zeros(tensor, *, new_shape):
    old_shape = tensor.shape
    padded = numpy.zeros(new_shape, dtype=tensor.dtype)
    padded[tuple(slice(None, s) for s in old_shape)] = tensor
    return padded

class CAHF_FCI(FCI):
    def __init__(self, mol, norb_cas, nele_cas, cahf):
        self.norb_cas, self.nele_cas, self.cahf = norb_cas, nele_cas, cahf
        super().__init__(mol)
    def make_rdm12(self, fcivec, norb, nelec, link_index=None, reorder=True):
        return self.cahf.casdm1, self.cahf.casdm2
    def make_rdm1(self, fcivec, norb, nelec, link_index=None):
        return self.cahf.casdm1

class CAHF(CASSCF):
    def __init__(self, mf_or_mol, norb_cas, nele_cas, nspin, ncore=None, frozen=None):
        ncas = sum(nele_cas)
        for i in range(len(nele_cas)):
            if (nele_cas[i] + nspin[i]) % 2 != 0: raise RuntimeError
        super().__init__(mf_or_mol, sum(norb_cas), (ncas//2+ncas%2, ncas//2), ncore, frozen)
        self.fcisolver = CAHF_FCI(self.mol, norb_cas, nele_cas, self)
        self.norb_cas, self.nele_cas, self.nspin = norb_cas, nele_cas, nspin
        self.casdm1, self.casdm2, self.casdm1_a, self.casdm1_b = make_cahf_rdm12(norb_cas, nele_cas, nspin)
        self.canonicalization = False
    def make_rdm1s(self, mo_coeff=None, ci=None, ncas=None, nelecas=None, ncore=None, **kwargs):
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if ncas is None: ncas = self.ncas
        if ncore is None: ncore = self.ncore
        mocore, mocas = mo_coeff[:,:ncore], mo_coeff[:,ncore:ncore+ncas]
        dmc = numpy.dot(mocore, mocore.conj().T)
        dma = dmc + reduce(numpy.dot, (mocas, self.casdm1_a, mocas.conj().T))
        dmb = dmc + reduce(numpy.dot, (mocas, self.casdm1_b, mocas.conj().T))
        return dma, dmb
    def casci(self, mo_coeff, ci0=None, eris=None, verbose=None, envs=None):
        mo_core, mo_cas = mo_coeff[:,:self.ncore], mo_coeff[:,self.ncore:self.ncore+self.ncas]
        hcore, energy_core, ncas = self.get_hcore(), self.energy_nuc(), sum(self.norb_cas)
        eri_cas = ao2mo.full(self.mol, mo_cas, verbose=self.verbose, max_memory=self.max_memory, aosym=1)
        eri_cas = numpy.reshape(eri_cas, (ncas, ncas, ncas, ncas))
        if mo_core.size == 0:
            corevhf = 0
        else:
            core_dm = numpy.dot(mo_core, mo_core.conj().T) * 2
            corevhf = self.get_veff(self.mol, core_dm)
            energy_core += numpy.einsum('ij,ji', core_dm, hcore).real
            energy_core += numpy.einsum('ij,ji', core_dm, corevhf).real * .5
            h1eff = hcore + corevhf
        casdm1_ao = reduce(numpy.dot, (mo_cas, self.casdm1, mo_cas.conj().T))
        energy_core_active = numpy.einsum('ij,ji', h1eff, casdm1_ao)
        energy_active = numpy.einsum('ijkl,ijkl', eri_cas, self.casdm2)*.5
        e_cas = energy_core_active + energy_active
        e_tot = e_cas + energy_core
        log = logger.new_logger(self, 4)
        if 'imicro' in envs:
            log.info('macro iter %3d (%3d JK  %3d micro), CAHF E = %#.15g  dE = % .8e',
                     envs['imacro'], envs['njk'], envs['imicro'], e_tot, e_tot-envs['elast'])
            log.info('               |grad[o]|=%5.3g  |maxRot[o]|=%5.3g',
                             envs['norm_gorb0'], envs['max_offdiag_u'])
        return e_tot, e_cas, None
    def update_casdm(self, mo, u, fcivec, e_cas, eris, envs={}):
        return self.casdm1, self.casdm2, None, None
    def _finalize(self):
        pass
    def get_ovlp(self):
        return self._scf.get_ovlp()

class CAHF_Mixed(CAHF):
    '''
    norb_cas: [a, b]; nele_cas: [x, y]
    the ground state is defined as single-shell CAHF with a orbitals and x+y electrons
    the excited state is defined as double-shell CAHF with a orbitals, x electrons in the first shell
        and b orbitals, y electrons in the second shell
    '''
    def __init__(self, mf_or_mol, norb_cas, nele_cas, nspin, ncore=None, frozen=None, weight=0.5):
        if not len(norb_cas) == len(nele_cas) == 2:
            raise RuntimeError
        super().__init__(mf_or_mol, norb_cas, nele_cas, nspin, ncore=None, frozen=None)
        casdm1, casdm2, casdm1_a, casdm1_b = make_cahf_rdm12([norb_cas[0]], [sum(nele_cas)], [sum(nspin)])
        def matrix_mix(m1, m2, weight=weight):
            m1 = pad_with_zeros(m1, new_shape=m2.shape)
            return weight*m1 + (1-weight)*m2
        self.casdm1 = matrix_mix(casdm1, self.casdm1)
        self.casdm2 = matrix_mix(casdm2, self.casdm2)
        self.casdm1_a = matrix_mix(casdm1_a, self.casdm1_a)
        self.casdm1_b = matrix_mix(casdm1_b, self.casdm1_b)

