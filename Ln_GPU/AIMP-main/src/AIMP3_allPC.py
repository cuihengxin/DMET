# AIMP 3.x version
# AIMP environment read from input file (using AIMPEnvLoader)
# Author: Shuoxue Li <lishuoxue@pku.edu.cn>

import os
import numpy as np
from pyscf import gto, lib
from pyscf.scf import _vhf, hf, rohf, uhf
from pyscf.dft import uks, rks, roks, gks
from src.EnvGenerator import xyz_parser

def make_rdm1(mo_coeff, nelec):
    mo_coeff = mo_coeff[:,:nelec]
    return 2. * np.einsum('ik,jk->ij', mo_coeff, mo_coeff)

def make_rdm1e(mo_energy, mo_coeff, nelec):
    mo_energy = mo_energy[:nelec]
    mo_coeff = mo_coeff[:,:nelec]
    return 2. * np.einsum('ik,k,jk->ij', mo_coeff, mo_energy, mo_coeff)

#Add by ZhangTeng 2023.07.21

def make_gdm1(mo_coeff, nelectron):
    mo_coeff = mo_coeff[:,:nelectron]
    return np.einsum('ik,jk->ij', mo_coeff, mo_coeff)

def make_gdm1e(mo_energy, mo_coeff, nelectron):
    mo_energy = mo_energy[:nelectron]
    mo_coeff = mo_coeff[:,:nelectron]
    return np.einsum('ik,k,jk->ij', mo_coeff, mo_energy, mo_coeff)


# mol1 : cluster molecule
# mol2 : environment molecule




def _get_elecclus_nucenv(mol1:gto.Mole, mol2:gto.Mole):
    nuc = 0.0
    for i in range(mol2.natm):
        mol1.set_rinv_origin(mol2.atom_coords()[i])
        nuc += mol2.atom_charges()[i] * mol1.intor('int1e_rinv')
    return -nuc

#Add by ZhangTeng 2023.07.18
def _get_elecclus_nucenv_GKS(mol1:gto.Mole, mol2:gto.Mole):
    nuc = 0.0
    for i in range(mol2.natm):
        mol1.set_rinv_origin(mol2.atom_coords()[i])
        nuc += mol2.atom_charges()[i] * mol1.intor('int1e_rinv')
    nuc_GKS = np.kron(np.array([[1, 0], [0, 1]]), nuc)
    return -nuc_GKS


def _get_nucclus_nucenv(mol1:gto.Mole, mol2:gto.Mole):
    drvec = mol1.atom_coords()[:,None] - mol2.atom_coords()
    drinv = 1. / np.sqrt(np.einsum('ijk->ij', drvec**2))
    nuc_energy = np.einsum('i,ij,j->', mol1.atom_charges(), drinv, mol2.atom_charges())
    return float(nuc_energy)

def _get_nucclus_elecenv(mol1:gto.Mole, mol2:gto.Mole):
    # return matrix of environment 
    rinvmat = 0.0
    for i in range(mol1.natm):
        mol2.set_rinv_origin(mol1.atom_coords()[i])
        rinvmat += mol1.atom_charges()[i] * mol2.intor('int1e_rinv')

    return rinvmat

# Batch operations

## return matrices











#######################################
# Added by Shuoxue Li (Mar 6, 2022)
# Orthogonality regularization




# 
################# ECP Contributions ###################

def get_elecclus_ecpenv(mol1:gto.Mole, mol2_lists):
    # shape (mol1.nao, mol1.nao)
    mol12 = mol1
    nb1 = mol1.nbas
    for mol2_list in mol2_lists:
        for mol2 in mol2_list:
            mol12 += mol2
    
    ecp1, ecptotal = 0., 0.
    if mol1.has_ecp():
        ecp1 = mol1.intor_symmetric("ECPscalar")
    if mol12.has_ecp():
        ecptotal = mol12.intor("ECPscalar", shls_slice=(0, nb1, 0, nb1))
    return ecptotal - ecp1 # reserve all the extra contributions to cluster electrons

def _get_ecpclus_elecenv(mol1:gto.Mole, mol2:gto.Mole):
    # shape (mol2.nao, mol2.nao)
    mol21 = mol2 + mol1
    nb2 = mol2.nbas
    ecp2 = 0
    if mol2.has_ecp():
        ecp2 = mol2.intor_symmetric("ECPscalar")
    ecptotal = mol21.intor("ECPscalar", shls_slice=(0, nb2, 0, nb2))
    return ecptotal - ecp2

def get_ecpclus_elecenv(mol1:gto.Mole, nsur, mol2_lists, dm2_list):
    # Scalar, energy contribution from cluster ECP potential to electrons in environments.
    e = 0.
    for i in range(nsur):
        mol2_list = mol2_lists[i]
        dm2 = dm2_list[i]
        f = 0.
        for mol2 in mol2_list:
            f += _get_ecpclus_elecenv(mol1, mol2)
        e += np.einsum("ij,ji->", dm2, f)
    return e

#Add By ZhangTeng 2023.7.21
def get_ecpclus_elecenv_GKS(mol1:gto.Mole, nsur, mol2_lists, dm2_list):
    # Scalar, energy contribution from cluster ECP potential to electrons in environments.
    e = 0.
    for i in range(nsur):
        mol2_list = mol2_lists[i]
        dm2 = dm2_list[i]
        f = 0.
        for mol2 in mol2_list:
            f += _get_ecpclus_elecenv(mol1, mol2)
        f_GKS = np.kron(np.array([[1, 0], [0, 1]]), f)
        e += np.einsum("ij,ji->", dm2, f_GKS)
    return e


###################### Mar 23rd #######################

def get_hcore(mf, mol=None):
    if mol is None: mol = mf.mol
    h0 = hf.get_hcore(mol = mol)
    h = h0

    # Adding ECP supportings Mar 23
    if mol.has_ecp():
        h += get_elecclus_ecpenv(mol, mf.mol2_lists)

    # Adding Point Charge ...
    if mf.with_pc2:
        print("========PC is added in hcore!==========")
        from src import pckit2
        hpc = pckit2.get_elecclus_nucenv_pc(
            mol, mf.pcparams.coords, mf.pcparams.charges)
        h += hpc
    else:
        print("========PC is NOT added in hcore!==========")

    return h




def energy_nuc(mf):
    enuc = mf.mol.energy_nuc()

    # Add ECP supportings Mar 23
    if mf.mol.has_ecp():
        enuc += get_ecpclus_elecenv(mf.mol, mf.nsur, mf.mol2_lists, mf.dm2_list)


    if mf.with_pc2:
        print("========PC is added in energy_nuc!==========")
        from src import pckit2
        enuc += pckit2.get_nucclus_nucenv_pc(mf.mol, mf.pcparams.coords, mf.pcparams.charges)
    else:
        print("========PC is NOT added in hcore!==========")
    return enuc










# AIMP Environment Loader

# General AIMP Class
class AIMPMixin:
    def __init__(self, mol1:gto.Mole):
        
        if os.getenv("AIMP_DEVICE", "gpu") == "gpu" and type(self) in (AIMP_RHF, AIMP_ROHF, AIMP_UHF):
            from src.aimp_gpu import enable_gpu_hf
            enable_gpu_hf(self)
        self.mol = mol1

        # orthogonality regularization parameter
        self.orthoreg_param = 0.0

        self.with_pc2 = False       
        self.pcparams = None

    def addPCParam2(self, pcParam):
        self.with_pc2 = True
        self.pcparams = pcParam

    def set_orthoreg_param(self, coef=0.5): # orthogonality
        self.orthoreg_param = coef

# AIMP branches (RHF/ROHF/UHF/RKS)
class AIMP_RHF(hf.RHF, AIMPMixin):
    def __init__(self, mol1:gto.Mole): 
        self.pcparams = None
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        hf.RHF.__init__(self, mol1)
        AIMPMixin.__init__(self, mol1)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPRHF
        return GradientAIMPRHF(self)

class AIMP_ROHF(rohf.ROHF, AIMPMixin):
    def __init__(self, mol1:gto.Mole):
        self.pcparams = None
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        hf.RHF.__init__(self, mol1)
        AIMPMixin.__init__(self, mol1)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPROHF
        return GradientAIMPROHF(self)

class AIMP_UHF(uhf.UHF, AIMPMixin):
    def __init__(self, mol1:gto.Mole):
        self.pcparams = None
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        hf.RHF.__init__(self, mol1)
        AIMPMixin.__init__(self, mol1)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPUHF
        return GradientAIMPUHF(self)

class AIMP_RKS(rks.RKS, AIMPMixin):
    def __init__(self, mol1:gto.Mole, xc="B3LYP"):
        self.pcparams = None
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        rks.RKS.__init__(self, mol1, xc=xc)
        AIMPMixin.__init__(self, mol1)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPRKS
        return GradientAIMPRKS(self)

#Add by TengZ 2023.06.01
class AIMP_UKS(uks.UKS, AIMPMixin):
    def __init__(self, mol1:gto.Mole, xc="B3LYP"):
        self.pcparams = None
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        uks.UKS.__init__(self, mol1, xc=xc)
        AIMPMixin.__init__(self, mol1)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPUKS
        return GradientAIMPUKS(self)



class AIMP_ROKS(roks.ROKS, AIMPMixin):
    def __init__(self, mol1:gto.Mole, xc='B3LYP'):
        self.pcparams = None
        self.nsur = len(self.mol2_lists)
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        roks.ROKS.__init__(self, mol1, xc=xc)
        AIMPMixin.__init__(self, mol1)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPROKS
        return GradientAIMPROKS(self)
    