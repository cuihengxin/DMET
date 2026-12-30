# AIMP 3.x version
# AIMP environment read from input file (using AIMPEnvLoader)
# Author: Shuoxue Li <lishuoxue@pku.edu.cn>

import numpy as np
from pyscf import gto
from pyscf.scf import _vhf, hf, rohf, uhf
from embed_sim import cahf, rdiis
from pyscf.dft import rks, roks,uks
from src.EnvGenerator import xyz_parser
import basis_set_exchange as bse
import os
from io import StringIO


def get_mol_name(mol):
    name1 = mol.splitlines()[0]
    name2 = name1.split()[0]
    return name2


def _loadtxt_auto(path):
    """兼容实数/复数 txt（复数可能带括号）。"""
    with open(path, "r") as f:
        head = "".join([next(f, "") for _ in range(5)])
    if "(" in head or "j" in head or "J" in head:
        with open(path, "r") as f:
            data = [line.replace("(", "").replace(")", "") for line in f]
        return np.loadtxt(StringIO("".join(data)), dtype=complex)
    return np.loadtxt(path)


def read_mo_coeff_files(molname, basedir="."):
    p_a = os.path.join(basedir, f"MO_COEFF_{molname}_alpha.txt")
    p_b = os.path.join(basedir, f"MO_COEFF_{molname}_beta.txt")
    p_r = os.path.join(basedir, f"MO_COEFF_{molname}.txt")
    if os.path.exists(p_a) and os.path.exists(p_b):
        return {"mode": "spin", "alpha": _loadtxt_auto(p_a), "beta": _loadtxt_auto(p_b)}
    if os.path.exists(p_r):
        return {"mode": "restricted", "coeff": _loadtxt_auto(p_r)}
    raise FileNotFoundError(f"MO_COEFF files not found for {molname} in {os.path.abspath(basedir)}")


def read_mo_energy_files(molname, basedir="."):
    p_a = os.path.join(basedir, f"MO_ENERGY_{molname}_alpha.txt")
    p_b = os.path.join(basedir, f"MO_ENERGY_{molname}_beta.txt")
    p_r = os.path.join(basedir, f"MO_ENERGY_{molname}.txt")
    if os.path.exists(p_a) and os.path.exists(p_b):
        return {"mode": "spin", "alpha": np.loadtxt(p_a), "beta": np.loadtxt(p_b)}
    if os.path.exists(p_r):
        return {"mode": "restricted", "energy": np.loadtxt(p_r)}
    raise FileNotFoundError(f"MO_ENERGY files not found for {molname} in {os.path.abspath(basedir)}")

def _dm1_from_coeff_nocc(mo_coeff, nocc):
    cocc = mo_coeff[:, :nocc]
    return np.einsum('ik,jk->ij', cocc, np.conjugate(cocc))
def _dme1_from_coeff_energy_nocc(mo_coeff, mo_energy, nocc):
    cocc = mo_coeff[:, :nocc]
    eocc = mo_energy[:nocc]
    return np.einsum('ik,k,jk->ij', cocc, eocc, np.conjugate(cocc))
def make_rdm1(mo_coeff, nelec):
    if mo_coeff.ndim == 1:
        mo_coeff = mo_coeff[:nelec]
    elif mo_coeff.ndim == 2:
        mo_coeff = mo_coeff[:,:nelec]

    return 2. * np.einsum('ik,jk->ij', mo_coeff, mo_coeff)

def make_rdm1e(mo_energy, mo_coeff, nelec):
    mo_energy = mo_energy[:nelec]
    if mo_coeff.ndim == 1:
        mo_coeff = mo_coeff[:nelec]
    elif mo_coeff.ndim == 2:
        mo_coeff = mo_coeff[:,:nelec]
    return 2. * np.einsum('ik,k,jk->ij', mo_coeff, mo_energy, mo_coeff)
'''
# by Cuihengxin 2026.02.26
# 新增：处理 UHF/UKS 的密度矩阵
def make_udm1(mo_coeff, nelec):
    # nelec 是元组 (nelec_alpha, nelec_beta)
    mo_coeff_a = mo_coeff[0][:, :nelec[0]]
    mo_coeff_b = mo_coeff[1][:, :nelec[1]]
    dm_a = np.einsum('ik,jk->ij', mo_coeff_a, mo_coeff_a)
    dm_b = np.einsum('ik,jk->ij', mo_coeff_b, mo_coeff_b)
    return dm_a + dm_b

# 新增：处理 UHF/UKS 的能量加权密度矩阵
def make_udm1e(mo_energy, mo_coeff, nelec):
    mo_energy_a = mo_energy[0][:nelec[0]]
    mo_energy_b = mo_energy[1][:nelec[1]]
    mo_coeff_a = mo_coeff[0][:, :nelec[0]]
    mo_coeff_b = mo_coeff[1][:, :nelec[1]]
    dme_a = np.einsum('ik,k,jk->ij', mo_coeff_a, mo_energy_a, mo_coeff_a)
    dme_b = np.einsum('ik,k,jk->ij', mo_coeff_b, mo_energy_b, mo_coeff_b)
    return dme_a + dme_b
# 新增：处理 ROHF/ROKS 的密度矩阵
def make_rodm1(mo_coeff, nelec): # 有问题，
    # nelec 是元组 (nelec_alpha, nelec_beta)
    na, nb = nelec
    mo_a = mo_coeff[:, :na]
    mo_b = mo_coeff[:, :nb]
    dm_a = np.einsum('ik,jk->ij', mo_a, mo_a)
    dm_b = np.einsum('ik,jk->ij', mo_b, mo_b)
    return dm_a + dm_b

# 新增：处理 ROHF/ROKS 的能量加权密度矩阵
def make_rodm1e(mo_energy, mo_coeff, nelec):
    na, nb = nelec
    mo_a = mo_coeff[:, :na]
    mo_b = mo_coeff[:, :nb]
    e_a = mo_energy[:na]
    e_b = mo_energy[:nb]
    dme_a = np.einsum('ik,k,jk->ij', mo_a, e_a, mo_a)
    dme_b = np.einsum('ik,k,jk->ij', mo_b, e_b, mo_b)
    return dme_a + dme_b'''
# mol1 : cluster molecule
# mol2 : environment molecule
def _get_jk(mol1:gto.Mole, mol2:gto.Mole, dm2):
    # return matrix of j and k
    mol12 = mol1 + mol2
    nb1 = mol1.nbas
    nb2 = mol2.nbas

    intor = mol12._add_suffix('int2e')

    slice_j = (0, nb1, 0, nb1, nb1, nb1+nb2, nb1, nb1+nb2)
    slice_k = (0, nb1, nb1, nb1+nb2, nb1, nb1+nb2, 0, nb1)

    j = _vhf.direct_mapdm(intor, 's4', 'lk->s1ij', dm2, 1,
    mol12._atm, mol12._bas, mol12._env, shls_slice=slice_j)
    k = _vhf.direct_mapdm(intor, 's1', 'jk->s1il', dm2, 1,
    mol12._atm, mol12._bas, mol12._env, shls_slice=slice_k)
    #print(j.shape)
    #print(k.shape)
    return (j, k)


def _get_jk_ab(mol1:gto.Mole, mol2:gto.Mole, dm2a, dm2b):
    dm2t = dm2a + dm2b
    j, _ = _get_jk(mol1, mol2, dm2t)
    _, ka = _get_jk(mol1, mol2, dm2a)
    _, kb = _get_jk(mol1, mol2, dm2b)
    return (j, ka, kb)

def _get_proj(mol1:gto.Mole, mol2:gto.Mole, dme):
    # return - | \psi+i \rangle \langle \psi_i | 
    S = gto.mole.intor_cross('int1e_ovlp', mol1, mol2)
    projmat = - np.einsum('ij,jk,lk->il', S, dme, S)
    return projmat

def _get_elecclus_nucenv(mol1:gto.Mole, mol2:gto.Mole):
    nuc = 0.0
    for i in range(mol2.natm):
        mol1.set_rinv_origin(mol2.atom_coords()[i])
        nuc += mol2.atom_charges()[i] * mol1.intor('int1e_rinv')
    return -nuc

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
def get_proj(mol1:gto.Mole, nsur, mol2_lists, dme2_list):
    # Support both spin-independent dme (array) and spin-resolved dme (tuple/list of (dme_a,dme_b)).
    # If any entry in dme2_list is spin-resolved, return a tuple (proj_a, proj_b).
    spin_flag = False
    for dme2 in dme2_list:
        if dme2 is None:
            continue
        if isinstance(dme2, (tuple, list)):
            spin_flag = True
            break

    if not spin_flag:
        f = 0
        for i in range(nsur):
            mol2_list = mol2_lists[i]
            dme2 = dme2_list[i]
            for mol2 in mol2_list:
                f += _get_proj(mol1, mol2, dme2)
        return f

    fa = 0
    fb = 0
    for i in range(nsur):
        mol2_list = mol2_lists[i]
        dme2 = dme2_list[i]
        if dme2 is None:
            dme2a = 0
            dme2b = 0
        else:
            if isinstance(dme2, (tuple, list)):
                dme2a, dme2b = dme2
            else:
                # only total provided: split equally
                dme2a = 0.5 * dme2
                dme2b = 0.5 * dme2

        for mol2 in mol2_list:
            fa += _get_proj(mol1, mol2, dme2a)
            fb += _get_proj(mol1, mol2, dme2b)
    return (fa, fb)

def get_jk(mol1:gto.Mole, nsur, mol2_lists, dm2_list, dm2ab_list=None):
    if os.getenv("AIMP_DEVICE", "gpu") == "gpu":
        from src.aimp_gpu import environment_jk
        return environment_jk(mol1, nsur, mol2_lists, dm2_list, dm2ab_list)
    j = 0.0
    if dm2ab_list is None:
        k = 0.0
        for i in range(nsur):
            mol2_list = mol2_lists[i]
            dm2 = dm2_list[i]
            for mol2 in mol2_list:
                dj, dk = _get_jk(mol1, mol2, dm2)
                j += dj
                k += dk
        return (j, k)

    ka = 0.0
    kb = 0.0
    for i in range(nsur):
        mol2_list = mol2_lists[i]
        dm2 = dm2_list[i]
        dm2ab = dm2ab_list[i]
        if dm2ab is None:
            dm2a = 0.5 * dm2
            dm2b = 0.5 * dm2
        else:
            dm2a, dm2b = dm2ab

        for mol2 in mol2_list:
            dj, dka, dkb = _get_jk_ab(mol1, mol2, dm2a, dm2b)
            j += dj
            ka += dka
            kb += dkb
    return (j, (ka, kb))

def get_elecclus_nucenv(mol1:gto.Mole, mol2_lists):
    f = 0
    for mol2_list in mol2_lists:
        for mol2 in mol2_list:
            f += _get_elecclus_nucenv(mol1, mol2)
    return f

## return scalars
def get_nucclus_nucenv(mol1:gto.Mole, mol2_lists):
    e = 0
    for mol2_list in mol2_lists:
        for mol2 in mol2_list:
            e += _get_nucclus_nucenv(mol1, mol2)
    return e

def get_nucclus_elecenv(mol1:gto.Mole, nsur, mol2_lists, dm2_list):
    e = 0.0
    for i in range(nsur):
        mol2_list = mol2_lists[i]
        dm2 = dm2_list[i]
        rinvmat = 0.0
        for mol2 in mol2_list:
            rinvmat += _get_nucclus_elecenv(mol1, mol2)
        e += np.einsum('ij,ji->', dm2, rinvmat)
    return - e


#######################################
# Added by Shuoxue Li (Mar 6, 2022)
# Orthogonality regularization

def _get_ortho_reg(mol1:gto.Mole, mol2:gto.Mole, dm2):
    S = gto.mole.intor_cross('int1e_ovlp', mol1, mol2)
    regmat = np.einsum('ij,jk,lk->il', S, dm2, S)
    return regmat

def get_ortho_reg(mol1:gto.Mole, nsur, mol2_lists, dm2_list, coef=0.5, dm2ab_list=None):
    print("=====ortho_reg_check=======")
    if dm2ab_list is None:
        print("="*50)
        print("Warning: dm2ab_list is not provided. Treating all dm2 entries as spin-independent for orthogonality regularization.")
        f = 0
        for i in range(nsur):
            mol2_list = mol2_lists[i]
            dm2 = dm2_list[i]

            # the coefficient sequence equals to charge dictionary in `load_env_from_xyz`
            if isinstance(coef, list) or isinstance(coef, tuple):
                coefi = coef[i]
            elif isinstance(coef, float) or isinstance(coef, int):
                coefi = coef

            for mol2 in mol2_list:
                f += coefi * _get_ortho_reg(mol1, mol2, dm2)
        return f

    fa = 0.0
    fb = 0.0
    for i in range(nsur):
        mol2_list = mol2_lists[i]
        dm2 = dm2_list[i]
        dm2ab = dm2ab_list[i]

        if dm2ab is None:
            dm2a = 0.5 * dm2
            dm2b = 0.5 * dm2
            print("Warning: dm2ab_list is provided but contains None entry. Treating it as equal split of dm2 for that entry.")
        else:
            dm2a, dm2b = dm2ab
            print("Using provided dm2ab for orthogonality regularization.")
        if isinstance(coef, list) or isinstance(coef, tuple):
            coefi = coef[i]
        elif isinstance(coef, float) or isinstance(coef, int):
            coefi = coef

        for mol2 in mol2_list:
            fa += coefi * _get_ortho_reg(mol1, mol2, dm2a)
            fb += coefi * _get_ortho_reg(mol1, mol2, dm2b)
    return (fa, fb)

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

###################### Mar 23rd #######################

def get_hcore(mf, mol=None):
    if mol is None: mol = mf.mol
    h0 = mf.x2c().get_hcore(mol = mol)
    j, k = get_jk(mol, mf.nsur, mf.mol2_lists, mf.dm2_list, getattr(mf, 'dm2ab_list', None))
    proj = get_proj(mol, mf.nsur, mf.mol2_lists, mf.dme2_list)
    nuc = get_elecclus_nucenv(mol, mf.mol2_lists)
    orthoreg = get_ortho_reg(mol, mf.nsur,
    mf.mol2_lists, mf.dm2_list, mf.orthoreg_param, getattr(mf, 'dm2ab_list', None))

    # Handle spin-resolved proj if provided
    print("=======PROJ=======")
    if isinstance(proj, (tuple, list)):
        print("Need to separate the PROJ term")
        pa, pb = proj
        proj_total = pa + pb

    else:
        print("USUAL 1 dim PROJ")
        pa = pb = 0.5 * proj
        proj_total = proj
    # Handle spin-resolved orthoreg if provided
    print("=======ORTHOREG========")
    if isinstance(orthoreg, (tuple, list)):
        print("Need to separate the orthoreg term ")
        rega, regb = orthoreg
        orthoreg_total = rega + regb
    else:
        print("usual 1 dim ORTHOREG")
        rega = regb = 0.5*  orthoreg
        orthoreg_total = orthoreg

    # build h for spin cases
    print("=======EXCHANGE========")
    if isinstance(k, tuple):
        ka, kb = k
        k_tot = ka + kb
    else:
        ka = 0.5 * k
        kb = 0.5 * k
        k_tot = k

    if isinstance(mf, (uhf.UHF, uks.UKS)):
        # (2, nao, nao)
        ha = h0 + 2 * pa + nuc + j + 2 * rega -  ka
        hb = h0 + 2* pb + nuc + j + 2* regb -  kb
        h = np.array((ha, hb))
    elif isinstance(mf, (rohf.ROHF, roks.ROKS)):
        ha = h0 + 2 * pa + nuc + j + 2 * rega -  ka
        hb = h0 + 2* pb + nuc + j + 2* regb -  kb
        h = 0.5 * (ha + hb)
    else:
        h_common = h0 + proj_total + nuc + j + orthoreg_total # 放入全部的投影和正交约束，得到的结果和原本的代码一致的；但是这种做法从物理上是有问题的? check公式之后，应该是没有问题的，使用这种，因此是UHF有问题
        #h_common = h0 + pa + nuc + j + rega # 从结果上是能量更高了，使用这种方式计算得到的单点能在RHF和UHF下一致的（此时用的是闭壳层spin0的Ni作为测试）20260305 abandon 这种方式不对

        h = h_common -  0.5 * k_tot

    '''if isinstance(k, tuple):
        print("Exchange term is also the two dim 数组")
        ka, kb = k
        if isinstance(mf, (uhf.UHF, uks.UKS)):
            print("UHF or UKS ")
            ha = h0 + pa + nuc + j + rega - ka
            hb = h0 + pb + nuc + j + regb - kb
            h = np.array((ha, hb))
        else:
            print("ROHF as")
            h_common = h0 + pa + nuc + j + orthoreg_total
            h = h_common - .5 * (ka + kb)
    else:
        print("This is the usual RHF instance")
        h_common = h0 + pa + nuc + j + orthoreg_total
        h = h_common - .5 * k'''

    # Adding ECP supportings Mar 23
    if mol.has_ecp():
        h += get_elecclus_ecpenv(mol, mf.mol2_lists)

    # Adding Point Charge ...
    if mf.with_pc2:
        from src import pckit2
        hpc = pckit2.get_elecclus_nucenv_pc(
            mol, mf.pcparams.coords, mf.pcparams.charges)# 逻辑上不受电子自旋的影响
        h += hpc
        print("h_PC is added!")
    else:
        print("h_PC is NOT added!")
    return h

def energy_nuc(mf):
    enuc = mf.mol.energy_nuc()
    enuc += get_nucclus_elecenv(mf.mol, mf.nsur, mf.mol2_lists, mf.dm2_list)

    # Add ECP supportings Mar 23
    if mf.mol.has_ecp():
        enuc += get_ecpclus_elecenv(mf.mol, mf.nsur, mf.mol2_lists, mf.dm2_list)

    nuc_nuc = get_nucclus_nucenv(mf.mol, mf.mol2_lists)
    enuc += nuc_nuc

    if mf.with_pc2:
        from src import pckit2
        enuc += pckit2.get_nucclus_nucenv_pc(mf.mol, mf.pcparams.coords, mf.pcparams.charges)
    return enuc

# AIMP Environment Loader
class AIMPEnvLoader:
    '''
    A loader for AIMP environments.
    '''
    def __init__(self, inputf):
        if isinstance(inputf, str):
            if inputf[-5:] == ".json":
                import json
                with open(inputf, "r") as f:
                    inputdict = json.load(f)
            elif inputf[-5:] == ".yaml":
                import yaml
                with open(inputf, "r") as f:
                    inputdict = yaml.safe_load(f)
            else:
                raise NotImplementedError(
                    "AIMPEnvLoader: Haven't supported other formats yet!"
                    )
        elif isinstance(inputf, dict): inputdict = inputf
        else: 
            raise TypeError(
                "AIMPEnvLoader: Only support string or dictionary input!"
                )

        self.envfile = inputdict["dir"]     # directory of environment file
        self.workdir = inputdict['workdir'] # working directory
        map = {}
        try:
            map_prim = inputdict["mapping"]
            for equatm, orgf, coord in map_prim:
                map[equatm] = {
                    "mapfile": orgf,
                    "equcoord": np.array(coord)
                }
        except: pass
        self.map = map

        self.chargedict = inputdict["charge"]
        try: self.spindict = inputdict["spin"]
        except KeyError: self.spindict = {}

        try: self.basis = inputdict["basis"]
        except KeyError: self.basis = "sto-3g"

        try: self.ecp = inputdict["ecp"]
        except KeyError: self.ecp = {}

        try: self.scf = inputdict["scf"]
        except KeyError: self.scf = {"calc": "hf"}

        self.mollst = []
        self.mollst_for_SCEI = [] #To save fake name
        self.dm2lst = []
        self.dm2ablst = []
        self.dme2lst = []
        self.xyzstr = ""

        self.totcoordlst = None

        if xyz_parser(self.envfile)[0] > 0:
            self.get_mol_list()
            self.get_dm_list()
            self.save_env_xyz()
    
    def get_mol_list(self):
        natm, dicts, lines = xyz_parser(self.envfile)
        count = 0
        #scan atom in charges in input file
        text_newcoord_allmol2 = []
        for atm in self.chargedict.keys():
            #mollst form [[],[],[]...] the number of sublists is the number of atoms in charges in input file
            self.mollst.append([])
            self.mollst_for_SCEI.append([])

            charge = self.chargedict[atm]
            spin = self.spindict.get(atm, 0)

            #scan atom in aimp.xyz
            for i in range(natm):
                atmstr = dicts[i]['atom']
                coord = dicts[i]['coordinate']
                line = lines[i]
                #The following if decides the difference between line and atomline
                #atm from charge, atmstr from xyz file, run following code only if atmstr is atm
                if atmstr == atm:
                    # read basis set see if it's str (from all atom) or dict (from specific atom)
                    if isinstance(self.basis, str): bs = self.basis
                    elif isinstance(self.basis, dict): bs = self.basis[atm]

                    # read ecp
                    if isinstance(self.ecp, str): 
                        if self.ecp[-4:] in [".dat", ".txt"]:
                            with open(self.ecp, 'r') as f:
                                ecp = f.read()
                        else: ecp = self.ecp
                    #ZhangTeng fix this bug 2024_9_12
                    elif isinstance(self.ecp, dict):
                        try: 
                            ecp = self.ecp[atm]
                            if isinstance(ecp, str) and ecp[-4:] in [".dat", ".txt"]:
                                with open(ecp, 'r') as f:
                                    ecp = f.read()
                            elif isinstance(ecp, dict):
                                ecp = ecp
                            else: 
                                ecp = ecp
                        except KeyError: ecp = {}

                    # read atom
                    if atmstr in self.map.keys():
                        fake_name = atmstr
                        equcoord = self.map[atmstr]["equcoord"]
                        mapfile = self.workdir + self.map[atmstr]["mapfile"]
                        _natm, _dicts, _lines = xyz_parser(mapfile)

                        atomline = ""
                        for j in range(_natm):
                            _atmstr = _dicts[j]['atom']
                            _coord = _dicts[j]['coordinate']
                            newcoord = _coord - equcoord + coord
                            _x, _y, _z = newcoord
                            atomline += "{} {:.8f} {:.8f} {:.8f} \n".format(
                                _atmstr, _x, _y, _z
                            )
                    else:
                        atomline = line
                        fake_name = atmstr

                    text_newcoord_allmol2.append(atomline.strip())

                    # Added for custom basis sets in the NWChem format
                    if "parse" in bs or 'load' in bs:
                        bs = eval(bs)

                    mol = gto.M(atom=atomline, basis=bs, ecp=ecp, charge=charge, spin = spin)
                        #mol.verbose = 0
                    #We need to save fakename of mapping atoms
                    self.mollst[count].append(mol)
                    self.mollst_for_SCEI[count].append({'mol': mol, 'fake_name': fake_name})
                    '''
                    So, after first cycle, all same kind mols correspoding to 
                    the first atom in charge are add to the first sublist in
                    mollist
                    '''
            count += 1
        np.savetxt("newcoord_aimp.xyz", text_newcoord_allmol2, fmt='%s')

    def save_env_xyz(self):
        """
        Output xyz file for the AIMP environment,
        help double check the correctness of environement building.
        """
        natm = 0
        xyzstr = ""
        for mol2_list in self.mollst:
            for mol2 in mol2_list:
                natm += mol2.natm
                molstr = mol2.atom
                if molstr[-1] != "\n": molstr += "\n"
                xyzstr += molstr
        xyzstr = "{}\n{}\n".format(natm, "Generated from Python") + xyzstr

        from src.EnvGenerator import xyz2coords
        self.totcoordlst = xyz2coords(xyzstr)
        self.xyzstr = xyzstr

    def write_env_xyz(self, fileo):
        with open(fileo, "w") as f:
            f.write(self.workdir + self.xyzstr)
    # this is the old version, which is not used for OPEN Shell 20260222
    def get_dm_list(self): 
        basedir = self.workdir
        for mol2_list in self.mollst_for_SCEI:
            mol2_info = mol2_list[0]
            mol2 = mol2_info['mol']
            fake_name = mol2_info.get('fake_name')
            #We only need the first one of mol2list since all mols in it are same
            nelec = mol2.nelec[0]
            mol2_atom = mol2.atom
            mol2_atom_lines = mol2_atom.splitlines()
            len_lines = len(mol2_atom_lines)
            if len_lines == 1:
                mol2name = get_mol_name(mol2.atom)
                print(mol2name + " is load")
            else:
                mol2name = fake_name
                print(mol2name + " is load")
            nelectron = mol2.nelectron

            coeff_data = read_mo_coeff_files(mol2name, basedir=basedir)
            energy_data = read_mo_energy_files(mol2name, basedir=basedir)

            calc_type = self.scf["calc"].lower()
            if calc_type in ('uhf', 'uks'):
                if coeff_data["mode"] != "spin" or energy_data["mode"] != "spin":
                    raise ValueError(f"{calc_type} requires alpha/beta MO files for {mol2name}")
                dm_a = _dm1_from_coeff_nocc(coeff_data["alpha"], mol2.nelec[0])
                dm_b = _dm1_from_coeff_nocc(coeff_data["beta"], mol2.nelec[1])
                dme_a = _dme1_from_coeff_energy_nocc(coeff_data["alpha"], energy_data["alpha"], mol2.nelec[0])
                dme_b = _dme1_from_coeff_energy_nocc(coeff_data["beta"], energy_data["beta"], mol2.nelec[1])
                print("UHF/UKS: Successfully loaded alpha and beta MO coefficients and energies for {}".format(mol2name))
                dm = dm_a + dm_b
                
                dme = dme_a + dme_b
                dm_ab = (dm_a, dm_b)

            elif calc_type in ('rohf', 'roks'):
                if coeff_data["mode"] == "spin" and energy_data["mode"] == "spin":
                    dm_a = _dm1_from_coeff_nocc(coeff_data["alpha"], mol2.nelec[0])
                    dm_b = _dm1_from_coeff_nocc(coeff_data["beta"], mol2.nelec[1])
                    dme_a = _dme1_from_coeff_energy_nocc(coeff_data["alpha"], energy_data["alpha"], mol2.nelec[0])
                    dme_b = _dme1_from_coeff_energy_nocc(coeff_data["beta"], energy_data["beta"], mol2.nelec[1])
                    dm = dm_a + dm_b
                    dme = dme_a + dme_b
                    dm_ab = (dm_a, dm_b)
                    print("ROHF/ROKS: Loaded spin-resolved MO coefficients and energies for {} with 2 dim".format(mol2name))
                else:
                    mo_coeff = coeff_data["coeff"]
                    mo_energy = energy_data["energy"]
                    dm_a = _dm1_from_coeff_nocc(mo_coeff, mol2.nelec[0])
                    dm_b = _dm1_from_coeff_nocc(mo_coeff, mol2.nelec[1])
                    dme_a = _dme1_from_coeff_energy_nocc(mo_coeff, mo_energy, mol2.nelec[0])
                    dme_b = _dme1_from_coeff_energy_nocc(mo_coeff, mo_energy, mol2.nelec[1])
                    dm = dm_a + dm_b
                    dme = dme_a + dme_b
                    dm_ab = (dm_a, dm_b)
                    print("ROHF/ROKS: Loaded spin-resolved MO coefficients and energies for {} with 1 dim".format(mol2name))

            else:
                # restricted
                mo_coeff = coeff_data["coeff"] if coeff_data["mode"] == "restricted" else coeff_data["alpha"]
                mo_energy = energy_data["energy"] if energy_data["mode"] == "restricted" else energy_data["alpha"]
                dm = make_rdm1(mo_coeff, nelec)
                dme = make_rdm1e(mo_energy, mo_coeff, nelec)
                dm_ab = (0.5 * dm, 0.5 * dm)
                print("RHF/KS: Successfully loaded MO coefficients and energies for {}. Treated as restricted.".format(mol2name))
            self.dm2lst.append(dm)
            self.dm2ablst.append(dm_ab)
            print("DM for {} is generated and added to dm2lst.".format(mol2name))
            if calc_type in ('uhf', 'uks', 'rohf', 'roks'):
                self.dme2lst.append((dme_a, dme_b))
                print("RO or U: DME for {} is generated and added to dme2lst. in RO or U".format(mol2name))
            else:
                print("RHF/KS: DME for {} is generated and added to dme2lst.".format(mol2name))
                self.dme2lst.append(dme)
    # new version of get_dm_list, which is used for OPEN Shell 20260222
# General AIMP Class
class AIMPMixin:
    def __init__(self, mol1:gto.Mole, loader:AIMPEnvLoader):
        
        if os.getenv("AIMP_DEVICE", "gpu") == "gpu" and type(self) in (AIMP_RHF, AIMP_ROHF, AIMP_UHF):
            from src.aimp_gpu import enable_gpu_hf
            enable_gpu_hf(self)
        self.mol = mol1
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dm2ab_list = loader.dm2ablst
        self.dme2_list = loader.dme2lst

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
    def __init__(self, mol1:gto.Mole, loader): 
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        hf.RHF.__init__(self, mol1)
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPRHF
        return GradientAIMPRHF(self)

class AIMP_ROHF(rohf.ROHF, AIMPMixin):
    def __init__(self, mol1:gto.Mole, loader):
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        #hf.RHF.__init__(self, mol1) # 原本的
        rohf.ROHF.__init__(self, mol1) # 应该调用ROHF的初始化
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPROHF
        return GradientAIMPROHF(self)
    
class AIMP_CAHF(cahf.CAHF, AIMPMixin):
    def __init__(self, mol1: gto.Mole, loader, ncas=7, nelecas=1, spin=1):
        # 初始化父类
        cahf.CAHF.__init__(self, mol1, ncas=ncas, nelecas=nelecas, spin=spin)
        AIMPMixin.__init__(self, mol1, loader)

        # 初始化AIMP_CAHF特有的参数
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    '''
    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPROHF
        return GradientAIMPROHF(self)
    '''

class AIMP_UHF(uhf.UHF, AIMPMixin):
    def __init__(self, mol1:gto.Mole, loader):
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        uhf.UHF.__init__(self, mol1)
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPUHF
        return GradientAIMPUHF(self)
# AIMP for broken-symmetry UHF cuihx 20260129
class AIMP_broksymHF(uhf.UHF, AIMPMixin):
    def __init__(self, mol1:gto.Mole, loader):
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        uhf.UHF.__init__(self, mol1)
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPUHF
        return GradientAIMPUHF(self)

class AIMP_UKS(uks.UKS, AIMPMixin):
    def __init__(self, mol1:gto.Mole, loader, xc="B3LYP"):
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dm2ab_list = loader.dm2ablst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        uks.UKS.__init__(self, mol1, xc=xc)
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    '''def energy_elec(self, dm=None, h1e=None, vhf=None):
        if dm is None: dm = self.make_rdm1()
        if h1e is None: h1e = self.get_hcore()
        if vhf is None: vhf = self.get_veff(self.mol, dm)
        
        # 判断 h1e 是否为自旋相关的（元组、列表或三维数组）
        if isinstance(h1e, (tuple, list)) or (isinstance(h1e, np.ndarray) and h1e.ndim == 3):
            if isinstance(h1e, (tuple, list)):
                h1a, h1b = h1e
            else:
                h1a, h1b = h1e[0], h1e[1]
            # 分别计算 alpha 和 beta 的能量贡献
            e1 = np.einsum('ij,ji->', h1a, dm[0]).real + \
                 np.einsum('ij,ji->', h1b, dm[1]).real
        else:
            # 如果 h1e 是自旋无关的，则按总密度计算
            e1 = np.einsum('ij,ji->', h1e, dm[0]+dm[1]).real

        ecoul = vhf.ecoul.real
        exc = vhf.exc.real
        e2 = ecoul + exc
        self.scf_summary['e1'] = e1
        self.scf_summary['coul'] = ecoul
        self.scf_summary['exc'] = exc
        return e1+e2, e2'''
    # 修一下 AIMP UKS在能量计算时候的bug
    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPUKS
        return GradientAIMPUKS(self)


class AIMP_RKS(rks.RKS, AIMPMixin):
    def __init__(self, mol1:gto.Mole, loader, xc="B3LYP"):
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        rks.RKS.__init__(self, mol1, xc=xc)
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPRKS
        return GradientAIMPRKS(self)

class AIMP_ROKS(roks.ROKS, AIMPMixin):
    def __init__(self, mol1:gto.Mole, loader, xc='B3LYP'):
        self.pcparams = None
        self.mol2_lists = loader.mollst
        self.nsur = len(self.mol2_lists)
        self.dm2_list = loader.dm2lst
        self.dme2_list = loader.dme2lst
        self.with_pc2 = False
        self.orthoreg_param = 0.5
        roks.ROKS.__init__(self, mol1, xc=xc)
        AIMPMixin.__init__(self, mol1, loader)

    get_hcore = get_hcore
    energy_nuc = energy_nuc

    def nuc_grad_method(self):
        from src.AIMP_grad import GradientAIMPROKS
        return GradientAIMPROKS(self)
    
