import sys, os
sys.path.append('/data/home/cuihx/pyscf_learn/LAMP_emb/')
sys.path.append('/data/home/cuihx/pyscf_learn/pyAutoMR/')
from embed_sim import rdiis,fragment_init_guess
from pyscf import scf
from src.AIMP3_DMET_SCEI_spin import AIMPEnvLoader, AIMP_RHF, AIMP_RKS, AIMP_ROHF, AIMP_ROKS, AIMP_UHF,AIMP_UKS
from src.pckit2 import OrganicPCLoader, PointChargeParams
from src.EnvGenerator import XYZParser
from pyscf import gto, lib
from pyscf.lib import chkfile
import yaml, getopt
import numpy as np
import basis_set_exchange as bse
from automr import guess
#from pyscf.dft import dftd3, dftd4




Ha2eV = 27.211324570273

workdir = "./"
inputdir = workdir + "input.yaml"
with open(inputdir, 'r') as f:
    inputdict = yaml.safe_load(f)
aimpdict = inputdict["aimp"]
clusterdict = inputdict["cluster"]

# Load AIMP environment
try: aimpdir = workdir + aimpdict["dir"]
except KeyError: aimpdir = workdir + "aimp.xyz"
aimpdict['dir'] = aimpdir
aimpdict['workdir'] = workdir
AIMP_LOADER = AIMPEnvLoader(aimpdict)
try: orthoreg = aimpdict["orthoreg"]
except: orthoreg = 0

# Load Point Charge Environment
try: 
    pcdict = inputdict["pointcharge"]
    try: is_organic = pcdict['organic']
    except KeyError: is_organic = False

    try: rawxyzdir = workdir + pcdict["rawxyzdir"]
    except KeyError: rawxyzdir = workdir + "rawChgs.xyz"

    if not is_organic:
        try: rawchgdir = workdir + pcdict["rawchgdir"]
        except KeyError: rawchgdir = workdir + "rawCharges.dat"
        pcparam_raw = PointChargeParams(rawxyzdir, rawchgdir)
    else:
        pcdict = aimpdict
        pcdict["dir"] = rawxyzdir
        pcdict['workdir'] = workdir
        pc_loader = OrganicPCLoader(pcdict)
        pcparam_raw = pc_loader.make_param()

    try: surfxyzdir = workdir + pcdict["surfxyzdir"]
    except KeyError: surfxyzdir = workdir + "surfChgs.xyz"
    try: surfchgdir = workdir + pcdict["surfchgdir"]
    except KeyError: surfchgdir = workdir + "surfaceCharges.dat"
    pcparam_surf = PointChargeParams(surfxyzdir, surfchgdir)

    PCPARAM = pcparam_raw + pcparam_surf

except: PCPARAM = None


# Load cluster molecule
try: ecp = clusterdict["ecp"]
except KeyError: ecp = {}
try: spin = clusterdict["spin"]
except KeyError: spin = 0

def aimp_calc(CLUS_MOL, scfdict, interpolation=False):

    scftype = scfdict["calc"].upper()

    if scftype in ['HF', 'RHF', 'TDHF', 'TDAHF']:
        MF = AIMP_RHF(CLUS_MOL, AIMP_LOADER)
    elif scftype in ['UHF', 'TDUHF']:
        MF = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
    elif scftype in ['ROHF']:
        MF = AIMP_ROHF(CLUS_MOL, AIMP_LOADER).density_fit()
    elif scftype in ['DFT', 'KS', 'RKS', 'TDDFT', 'TDKS']:
        try: xc = clusterdict['scf']['xc']
        except KeyError: xc = 'b3lyp'
        MF = AIMP_RKS(CLUS_MOL, AIMP_LOADER, xc=xc)
    elif scftype in ['ROKS']:
        try: xc = clusterdict['scf']['xc']
        except KeyError: xc = "b3lyp"
        MF = AIMP_ROKS(CLUS_MOL, AIMP_LOADER, xc=xc)
    else:
        raise NotImplementedError("Other tags have not been implemented yet!")

    if PCPARAM is not None: MF.addPCParam2(PCPARAM)
    MF.set_orthoreg_param(orthoreg)

    # checkpoint file for TDA method
    try: MF.chkfile = workdir + inputdict['chkfile']
    except KeyError: pass
    
    return MF

# AIMP Energy calculation 
if inputdict["type"].upper() in ["GEO_OPT", "GEOM_OPT", "RELAX", "GEOMOPT", "ENERGY"]:
    try: clusterdir = workdir + clusterdict["dir"]
    except KeyError: clusterdir = workdir + "cluster.xyz"

    # added for custom basis sets in the NWChem format
    for basis in clusterdict["basis"]:
        if 'parse' in clusterdict["basis"][basis] or 'load' in clusterdict["basis"][basis]:
            clusterdict["basis"][basis] = eval(clusterdict["basis"][basis])
    
    CLUS_MOL = gto.M(atom=clusterdir, basis=clusterdict["basis"], charge=clusterdict["charge"], spin=spin, verbose=4)
    scfdict = clusterdict["scf"]

    MF = aimp_calc(CLUS_MOL, scfdict)
    #MF.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=CLUS_MOL.search_ao_label(['Ce.*']),power=0.2)
    MF.max_cycle = 3000
    MF.conv_tol = 1e-07
    if os.path.exists(MF.chkfile):
        print("Load from chk file.")
        MF.init_guess = 'chk'
        scfdat = chkfile.load(MF.chkfile,'scf')
        MF.e_tot = scfdat['e_tot']
        MF.mo_coeff = scfdat['mo_coeff']
        MF.mo_occ = scfdat['mo_occ']
        MF.mo_energy = scfdat['mo_energy']
        #MF.kernel()
    else:
        MF.init_guess = 'atom'
        print()
        print("Ready for MF.kernel().")
        MF.kernel()
if inputdict["type"].upper() in ["BROKEN_SYM"]:
    try: clusterdir = workdir + clusterdict["dir"]
    except KeyError: clusterdir = workdir + "cluster.xyz"

    # added for custom basis sets in the NWChem format
    for basis in clusterdict["basis"]:
        if 'parse' in clusterdict["basis"][basis] or 'load' in clusterdict["basis"][basis]:
            clusterdict["basis"][basis] = eval(clusterdict["basis"][basis])
    
    CLUS_MOL = gto.M(atom=clusterdir, basis=clusterdict["basis"], charge=clusterdict["charge"], spin=spin, verbose=4)
    scfdict = clusterdict["scf"]
    scftype = scfdict["calc"].upper()

    # --- ADDED: Checkpoint detection ---
    try: oldchk_path = workdir + inputdict['oldchkfile']
    except KeyError: oldchk_path = None
    try: chk_path = workdir + inputdict['chkfile'] # new chk file for  calculation
    except KeyError: chk_path = None
    dm_high = None

    if oldchk_path and os.path.exists(oldchk_path):
        print(f"Found checkpoint file {oldchk_path}, skipping fragment guess and utilizing it for read.")
    else:
        # --- Existing fragment guess logic (Indented) ---
        try:
            # 兼容输入是单个数字或列表的情况
            raw_flipsite = clusterdict["flipsite"]
            if isinstance(raw_flipsite, (int, float)):
                flipsite = [int(raw_flipsite)]
            else:
                flipsite = list(raw_flipsite)
        except KeyError:
            raise KeyError("input.yaml 的 cluster 部分缺少 'flipsite' 参数!")
        # ---------------
        # first do fragment guess to get a better initial guess within center
        try:
            raw_frags = clusterdict['fragments']
            frag_info = []
            for item in raw_frags:
                # 复制一份数据
                if isinstance(item, str):
                    frag = eval(item)
                else:
                    frag = item.copy()
                indices_input = frag['atom_indices']
                real_indices = []
                
                # 支持解析字符串范围 (如 "0-5, 8") 或直接读取列表
                if isinstance(indices_input, str):
                    # 移除空格并按逗号分割
                    parts = [p.strip() for p in str(indices_input).split(',')]
                    for part in parts:
                        if '-' in part:
                            start, end = map(int, part.split('-'))
                            real_indices.extend(range(start, end + 1))
                        else:
                            real_indices.append(int(part))
                elif isinstance(indices_input, (list, tuple, int)):
                    if isinstance(indices_input, int):
                        real_indices = [indices_input]
                    else:
                        real_indices = list(indices_input)
                else:
                    raise ValueError(f"Invalid atom_indices format: {indices_input}")
                
                frag['atom_indices'] = real_indices
                frag_info.append(frag)
                print(f"Loaded fragment: charge={frag['charge']}, spin={frag['spin']}, atoms={frag['atom_indices']}")

        except KeyError:
            raise KeyError("input.yaml 的 cluster 部分缺少 'fragments' 定义！")
        new_mol, dm, mo, occ = fragment_init_guess.init_guess_by_fragment(CLUS_MOL, clusterdir, frag_info, basis=clusterdict["basis"], spin=spin, charge=clusterdict["charge"])
        newmf = AIMP_ROHF(new_mol, AIMP_LOADER)
        #newmf = AIMP_UHF(new_mol, AIMP_LOADER)
        # 问题在于，直接用PBE去计算根本收敛不到想要的态，不知道是AIMP的问题还是初始生成的波函数不够好

        # 因此解决方式就是先在RHF or UHF进行收敛在去在新的DFT下计算

        newmf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=new_mol.search_ao_label([r'^0\s+Ni\b', r'^1\s+Ni\b']),power=0.2)
        #newmf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=new_mol.search_ao_label(['Ni.*']),power=0.2)

        newmf.level_shift = 2.5
        newmf.conv_tol = 1e-2
        newmf.max_cycle = 3000
        newmf.chkfile = "fragment_guess.chk"
        #if PCPARAM is not None:
        #   newmf.addPCParam2(PCPARAM)
        #  print("Point charges added to calculation.")

        newmf.kernel(dm0=dm)
        newmf.analyze()
        print("Mulliken population analysis of fragment guess:")
        #newmf.mulliken_pop_meta_lowdin_ao()
        dm_new_mol = newmf.make_rdm1()
        dm_high = scf.addons.project_dm_nr2nr(new_mol, dm_new_mol, CLUS_MOL)
        #print(f"Flip spin on site {flipsite}")
        highspin = spin
        if scftype in ['UHF', 'TDUHF']:
            mf_uhf = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
        elif scftype in ['UKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            mf_uhf = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
            mf_uhf.max_cycle = 3000
            mf_uhf.conv_tol = 1e-04
            mf_uhf.mol.spin = highspin
            if PCPARAM is not None:
                mf_uhf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_uhf.set_orthoreg_param(orthoreg)

            mf_uhf.kernel(dm0=dm_high)
            mf_uhf.analyze()
            dm_high = mf_uhf.make_rdm1()

            mf_uhf = AIMP_UKS(CLUS_MOL, AIMP_LOADER,xc=xc)

            mf_uhf.max_cycle = 3000
            mf_uhf.conv_tol = 1e-04
            mf_uhf.mol.spin = highspin
            if PCPARAM is not None:
                mf_uhf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_uhf.set_orthoreg_param(orthoreg)

            mf_uhf.kernel(dm0=dm_high)
            mf_uhf.analyze()
            dm_high = mf_uhf.make_rdm1()

            mf = guess._flipspin(mf_uhf, highspin = highspin, flipstyle='site', site=flipsite, loc='boys',cycle = 100,dm=dm_high)
            #mf = guess._flipspin(CLUS_MOL, highspin = highspin, flipstyle='site', site=flipsite, dm=dm_high)

            mf.analyze()
            dm_bs = mf.make_rdm1()
        elif scftype in ['RKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            mf_hf = AIMP_ROHF(CLUS_MOL, AIMP_LOADER)
            mf_hf.max_cycle = 3000
            mf_hf.conv_tol = 1e-04
            if PCPARAM is not None:
                mf_hf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_hf.set_orthoreg_param(orthoreg)
            mf_hf.kernel(dm0=dm_high)
            mf_hf.analyze()
            dm_high = mf_hf.make_rdm1()

            mf_roks = AIMP_ROKS(CLUS_MOL, AIMP_LOADER,xc=xc)
            mf_roks.chkfile = "fragment_roks.chk"

            mf_roks.max_cycle = 3000
            mf_roks.conv_tol = 1e-04
            if PCPARAM is not None:
                mf_roks.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_roks.set_orthoreg_param(orthoreg)

            mf_roks.kernel(dm0=dm_high)
            mf_roks.analyze()
            dm_high = mf_roks.make_rdm1()

    #print(f"Flip spin on site {flipsite}")
### 不行 因为ROHF不能描述开壳层单重态
    try: xc = clusterdict['scf']['xc']
    except KeyError: xc = 'b3lyp'

    MF = AIMP_UKS(CLUS_MOL, AIMP_LOADER,xc=xc)
    MF.set_orthoreg_param(orthoreg)
    MF.max_cycle = 3000
    MF.conv_tol = 1e-06
    MF.level_shift = 1.0

    # Set low spin for BS calculation
    target_spin = CLUS_MOL.nelectron % 2
    MF.mol.spin = target_spin
    print(f"Broken symmetry target spin set to: {target_spin}")
    if PCPARAM is not None: 
        MF.addPCParam2(PCPARAM)
        print("Point charges added to calculation.")    
    
    if dm_high is not None and chk_path is not None:
        MF.chkfile = chk_path
        MF.kernel(dm0=dm_high)
    elif dm_high is not None and chk_path is None:
        MF.kernel(dm0=dm_high)
    elif dm_high is None and oldchk_path is not None and os.path.exists(oldchk_path) and chk_path is not None:
        MF.init_guess = oldchk_path
        MF.chkfile = chk_path
        MF.kernel()
    elif dm_high is None and oldchk_path is not None and os.path.exists(oldchk_path) and chk_path is None:
        MF.chkfile = oldchk_path
        MF.init_guess = oldchk_path
        MF.kernel()
    elif dm_high is None and oldchk_path is None and chk_path is not None:
        MF.chkfile = chk_path
        MF.kernel()
    MF.analyze()

if inputdict["type"].upper() in ["COSP"]:
    try: clusterdir = workdir + clusterdict["dir"]
    except KeyError: clusterdir = workdir + "cluster.xyz"

    # added for custom basis sets in the NWChem format
    for basis in clusterdict["basis"]:
        if 'parse' in clusterdict["basis"][basis] or 'load' in clusterdict["basis"][basis]:
            clusterdict["basis"][basis] = eval(clusterdict["basis"][basis])
    
    CLUS_MOL = gto.M(atom=clusterdir, basis=clusterdict["basis"], charge=clusterdict["charge"], spin=spin, verbose=4)
    scfdict = clusterdict["scf"]
    scftype = scfdict["calc"].upper()

    # --- ADDED: Checkpoint detection ---
    try: oldchk_path = workdir + inputdict['oldchkfile']
    except KeyError: oldchk_path = None
    try: chk_path = workdir + inputdict['chkfile'] # new chk file for  calculation
    except KeyError: chk_path = None
    dm_high = None

    if oldchk_path and os.path.exists(oldchk_path):
        print(f"Found checkpoint file {oldchk_path}, skipping RDIIS SCF and utilizing it for read.")
    else:
        # --- Existing fragment guess logic (Indented) ---
        try:
            # 兼容输入是单个数字或列表的情况
            raw_flipsite = clusterdict["flipsite"]
            if isinstance(raw_flipsite, (int, float)):
                flipsite = [int(raw_flipsite)]
            else:
                flipsite = list(raw_flipsite)
        except KeyError:
            raise KeyError("input.yaml 的 cluster 部分缺少 'flipsite' 参数!")
        # ---------------
        # first do fragment guess to get a better initial guess within center
        try:
            raw_frags = clusterdict['fragments']
            frag_info = []
            for item in raw_frags:
                # 复制一份数据
                if isinstance(item, str):
                    frag = eval(item)
                else:
                    frag = item.copy()
                indices_input = frag['atom_indices']
                real_indices = []
                
                # 支持解析字符串范围 (如 "0-5, 8") 或直接读取列表
                if isinstance(indices_input, str):
                    # 移除空格并按逗号分割
                    parts = [p.strip() for p in str(indices_input).split(',')]
                    for part in parts:
                        if '-' in part:
                            start, end = map(int, part.split('-'))
                            real_indices.extend(range(start, end + 1))
                        else:
                            real_indices.append(int(part))
                elif isinstance(indices_input, (list, tuple, int)):
                    if isinstance(indices_input, int):
                        real_indices = [indices_input]
                    else:
                        real_indices = list(indices_input)
                else:
                    raise ValueError(f"Invalid atom_indices format: {indices_input}")
                
                frag['atom_indices'] = real_indices
                frag_info.append(frag)
                print(f"Loaded fragment: charge={frag['charge']}, spin={frag['spin']}, atoms={frag['atom_indices']}")

        except KeyError:
            raise KeyError("input.yaml 的 cluster 部分缺少 'fragments' 定义！")
        new_mol, dm, mo, occ = fragment_init_guess.init_guess_by_fragment(CLUS_MOL, clusterdir, frag_info, basis=clusterdict["basis"], spin=spin, charge=clusterdict["charge"])
        newmf = AIMP_ROHF(new_mol, AIMP_LOADER)
        #newmf = AIMP_UHF(new_mol, AIMP_LOADER)
        # 问题在于，直接用PBE去计算根本收敛不到想要的态，不知道是AIMP的问题还是初始生成的波函数不够好

        # 因此解决方式就是先在RHF or UHF进行收敛在去在新的DFT下计算

        newmf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=new_mol.search_ao_label('Co.*'),power=0.2)
        #newmf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=new_mol.search_ao_label(['Ni.*']),power=0.2)

        newmf.level_shift = 2.5
        newmf.conv_tol = 1e-2
        newmf.max_cycle = 3000
        newmf.chkfile = "fragment_guess_rohf.chk"
        #if PCPARAM is not None:
        #   newmf.addPCParam2(PCPARAM)
        #  print("Point charges added to calculation.")

        newmf.kernel(dm0=dm)
        newmf.analyze()
        print("Mulliken population analysis of fragment guess:")
        #newmf.mulliken_pop_meta_lowdin_ao()
        dm_new_mol = newmf.make_rdm1()
        dm_high = scf.addons.project_dm_nr2nr(new_mol, dm_new_mol, CLUS_MOL)
        #print(f"Flip spin on site {flipsite}")
        highspin = spin
        if scftype in ['UHF', 'TDUHF']:
            mf_uhf = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
        elif scftype in ['UKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            mf_uhf = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
            mf_uhf.max_cycle = 3000
            mf_uhf.conv_tol = 1e-04
            mf_uhf.mol.spin = highspin
            if PCPARAM is not None:
                mf_uhf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_uhf.set_orthoreg_param(orthoreg)

            mf_uhf.kernel(dm0=dm_high)
            mf_uhf.analyze()
            dm_high = mf_uhf.make_rdm1()
            mf_uhf.mulliken_meta_spin()
            mf_uhf = AIMP_UKS(CLUS_MOL, AIMP_LOADER,xc=xc)

            mf_uhf.max_cycle = 3000
            mf_uhf.conv_tol = 1e-04
            mf_uhf.mol.spin = highspin
            if PCPARAM is not None:
                mf_uhf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_uhf.set_orthoreg_param(orthoreg)

            mf_uhf.kernel(dm0=dm_high)
            mf_uhf.analyze()
            dm_high = mf_uhf.make_rdm1()
            mf_uhf.mulliken_meta_spin()

            #mf = guess._flipspin(mf_uhf, highspin = highspin, flipstyle='site', site=flipsite, loc='boys',cycle = 100,dm=dm_high)
            #mf = guess._flipspin(CLUS_MOL, highspin = highspin, flipstyle='site', site=flipsite, dm=dm_high)

            #mf.analyze()
            #dm_bs = mf.make_rdm1()
        elif scftype in ['RKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            mf_hf = AIMP_ROHF(CLUS_MOL, AIMP_LOADER)
            mf_hf.max_cycle = 3000
            mf_hf.conv_tol = 1e-04
            if PCPARAM is not None:
                mf_hf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_hf.set_orthoreg_param(orthoreg)
            mf_hf.kernel(dm0=dm_high)
            mf_hf.analyze()
            dm_high = mf_hf.make_rdm1()

            mf_roks = AIMP_ROKS(CLUS_MOL, AIMP_LOADER,xc=xc)
            mf_roks.chkfile = "fragment_roks.chk"

            mf_roks.max_cycle = 3000
            mf_roks.conv_tol = 1e-04
            if PCPARAM is not None:
                mf_roks.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_roks.set_orthoreg_param(orthoreg)

            mf_roks.kernel(dm0=dm_high)
            mf_roks.analyze()
            dm_high = mf_roks.make_rdm1()

    #print(f"Flip spin on site {flipsite}")
### 不行 因为ROHF不能描述开壳层单重态
    try: xc = clusterdict['scf']['xc']
    except KeyError: xc = 'b3lyp'

    MF = AIMP_UKS(CLUS_MOL, AIMP_LOADER,xc=xc)
    MF.set_orthoreg_param(orthoreg)
    MF.max_cycle = 3000
    MF.conv_tol = 1e-06
    MF.level_shift = 1.0

    # Set low spin for BS calculation
    #target_spin = CLUS_MOL.nelectron % 2
    MF.mol.spin = spin
    print(f"SPIN set to: {spin}")
    if PCPARAM is not None: 
        MF.addPCParam2(PCPARAM)
        print("Point charges added to calculation.")    
    
    if dm_high is not None and chk_path is not None:
        MF.chkfile = chk_path
        MF.kernel(dm0=dm_high)
    elif dm_high is not None and chk_path is None:
        MF.kernel(dm0=dm_high)
    elif dm_high is None and oldchk_path is not None and os.path.exists(oldchk_path) and chk_path is not None:
        MF.init_guess = oldchk_path
        MF.chkfile = chk_path
        MF.kernel()
    elif dm_high is None and oldchk_path is not None and os.path.exists(oldchk_path) and chk_path is None:
        MF.chkfile = oldchk_path
        MF.init_guess = oldchk_path
        MF.kernel()
    elif dm_high is None and oldchk_path is None and chk_path is not None:
        MF.chkfile = chk_path
        MF.kernel()
    MF.analyze()
    MF.mulliken_meta_spin()

if inputdict["type"].upper() in ["COTS"]:
    try: clusterdir = workdir + clusterdict["dir"]
    except KeyError: clusterdir = workdir + "cluster.xyz"

    # added for custom basis sets in the NWChem format
    for basis in clusterdict["basis"]:
        if 'parse' in clusterdict["basis"][basis] or 'load' in clusterdict["basis"][basis]:
            clusterdict["basis"][basis] = eval(clusterdict["basis"][basis])
    
    CLUS_MOL = gto.M(atom=clusterdir, basis=clusterdict["basis"], charge=clusterdict["charge"], spin=spin, verbose=4)
    scfdict = clusterdict["scf"]
    scftype = scfdict["calc"].upper()

    # --- ADDED: Checkpoint detection ---
    try: oldchk_path = workdir + inputdict['oldchkfile']
    except KeyError: oldchk_path = None
    try: chk_path = workdir + inputdict['chkfile'] # new chk file for  calculation
    except KeyError: chk_path = None
    dm_high = None

    if oldchk_path and os.path.exists(oldchk_path):
        print(f"Found checkpoint file {oldchk_path}, skipping RDIIS SCF and utilizing it for read.")
    else:
        # --- Existing fragment guess logic (Indented) ---
        try:
            # 兼容输入是单个数字或列表的情况
            raw_flipsite = clusterdict["flipsite"]
            if isinstance(raw_flipsite, (int, float)):
                flipsite = [int(raw_flipsite)]
            else:
                flipsite = list(raw_flipsite)
        except KeyError:
            raise KeyError("input.yaml 的 cluster 部分缺少 'flipsite' 参数!")
        # ---------------
        # first do fragment guess to get a better initial guess within center
        try:
            raw_frags = clusterdict['fragments']
            frag_info = []
            for item in raw_frags:
                # 复制一份数据
                if isinstance(item, str):
                    frag = eval(item)
                else:
                    frag = item.copy()
                indices_input = frag['atom_indices']
                real_indices = []
                
                # 支持解析字符串范围 (如 "0-5, 8") 或直接读取列表
                if isinstance(indices_input, str):
                    # 移除空格并按逗号分割
                    parts = [p.strip() for p in str(indices_input).split(',')]
                    for part in parts:
                        if '-' in part:
                            start, end = map(int, part.split('-'))
                            real_indices.extend(range(start, end + 1))
                        else:
                            real_indices.append(int(part))
                elif isinstance(indices_input, (list, tuple, int)):
                    if isinstance(indices_input, int):
                        real_indices = [indices_input]
                    else:
                        real_indices = list(indices_input)
                else:
                    raise ValueError(f"Invalid atom_indices format: {indices_input}")
                
                frag['atom_indices'] = real_indices
                frag_info.append(frag)
                print(f"Loaded fragment: charge={frag['charge']}, spin={frag['spin']}, atoms={frag['atom_indices']}")

        except KeyError:
            raise KeyError("input.yaml 的 cluster 部分缺少 'fragments' 定义！")
        new_mol, dm, mo, occ = fragment_init_guess.init_guess_by_fragment(CLUS_MOL, clusterdir, frag_info, basis=clusterdict["basis"], spin=spin, charge=clusterdict["charge"])
        newmf = AIMP_ROHF(new_mol, AIMP_LOADER)
        #newmf = AIMP_UHF(new_mol, AIMP_LOADER)
        # 问题在于，直接用PBE去计算根本收敛不到想要的态，不知道是AIMP的问题还是初始生成的波函数不够好

        # 因此解决方式就是先在RHF or UHF进行收敛在去在新的DFT下计算

        newmf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=new_mol.search_ao_label('Co.*'),power=0.2)
        #newmf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=new_mol.search_ao_label(['Ni.*']),power=0.2)

        newmf.level_shift = 2.5
        newmf.conv_tol = 1e-2
        newmf.max_cycle = 3000
        newmf.chkfile = "fragment_guess_rohf.chk"
        #if PCPARAM is not None:
        #   newmf.addPCParam2(PCPARAM)
        #  print("Point charges added to calculation.")

        newmf.kernel(dm0=dm)
        newmf.analyze()
        print("Mulliken population analysis of fragment guess:")
        #newmf.mulliken_pop_meta_lowdin_ao()
        dm_new_mol = newmf.make_rdm1()
        dm_high = scf.addons.project_dm_nr2nr(new_mol, dm_new_mol, CLUS_MOL)
        #print(f"Flip spin on site {flipsite}")
        highspin = spin
        if scftype in ['UHF', 'TDUHF']:
            mf_uhf = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
        elif scftype in ['UKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            mf_uhf = AIMP_UHF(CLUS_MOL, AIMP_LOADER)
            mf_uhf.max_cycle = 3000
            mf_uhf.conv_tol = 1e-04
            mf_uhf.mol.spin = highspin
            if PCPARAM is not None:
                mf_uhf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_uhf.set_orthoreg_param(orthoreg)

            mf_uhf.kernel(dm0=dm_high)
            mf_uhf.analyze()
            dm_high = mf_uhf.make_rdm1()
            mf_uhf.mulliken_meta_spin()
            mf_uhf = AIMP_UKS(CLUS_MOL, AIMP_LOADER,xc=xc)

            mf_uhf.max_cycle = 3000
            mf_uhf.conv_tol = 1e-04
            mf_uhf.mol.spin = highspin
            if PCPARAM is not None:
                mf_uhf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_uhf.set_orthoreg_param(orthoreg)

            mf_uhf.kernel(dm0=dm_high)
            mf_uhf.analyze()
            dm_high = mf_uhf.make_rdm1()
            mf_uhf.mulliken_meta_spin()

            #mf = guess._flipspin(mf_uhf, highspin = highspin, flipstyle='site', site=flipsite, loc='boys',cycle = 100,dm=dm_high)
            #mf = guess._flipspin(CLUS_MOL, highspin = highspin, flipstyle='site', site=flipsite, dm=dm_high)

            #mf.analyze()
            #dm_bs = mf.make_rdm1()
        elif scftype in ['RKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            mf_hf = AIMP_ROHF(CLUS_MOL, AIMP_LOADER)
            mf_hf.max_cycle = 3000
            mf_hf.conv_tol = 1e-04
            if PCPARAM is not None:
                mf_hf.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_hf.set_orthoreg_param(orthoreg)
            mf_hf.kernel(dm0=dm_high)
            mf_hf.analyze()
            dm_high = mf_hf.make_rdm1()

            mf_roks = AIMP_ROKS(CLUS_MOL, AIMP_LOADER,xc=xc)
            mf_roks.chkfile = "fragment_roks.chk"

            mf_roks.max_cycle = 3000
            mf_roks.conv_tol = 1e-04
            if PCPARAM is not None:
                mf_roks.addPCParam2(PCPARAM)
                print("Point charges added to calculation.")
            mf_roks.set_orthoreg_param(orthoreg)

            mf_roks.kernel(dm0=dm_high)
            mf_roks.analyze()
            dm_high = mf_roks.make_rdm1()

    #print(f"Flip spin on site {flipsite}")
### 不行 因为ROHF不能描述开壳层单重态
    try: xc = clusterdict['scf']['xc']
    except KeyError: xc = 'b3lyp'

    MF = AIMP_UKS(CLUS_MOL, AIMP_LOADER,xc=xc)
    MF.set_orthoreg_param(orthoreg)
    MF.max_cycle = 3000
    MF.conv_tol = 1e-06
    MF.level_shift = 1.0

    # Set low spin for BS calculation
    #target_spin = CLUS_MOL.nelectron % 2
    MF.mol.spin = spin
    print(f"SPIN set to: {spin}")
    if PCPARAM is not None: 
        MF.addPCParam2(PCPARAM)
        print("Point charges added to calculation.")    
    
    if dm_high is not None and chk_path is not None:
        MF.chkfile = chk_path
        MF.kernel(dm0=dm_high)
    elif dm_high is not None and chk_path is None:
        MF.kernel(dm0=dm_high)
    elif dm_high is None and oldchk_path is not None and os.path.exists(oldchk_path) and chk_path is not None:
        MF.init_guess = oldchk_path
        MF.chkfile = chk_path
        MF.kernel()
    elif dm_high is None and oldchk_path is not None and os.path.exists(oldchk_path) and chk_path is None:
        MF.chkfile = oldchk_path
        MF.init_guess = oldchk_path
        MF.kernel()
    elif dm_high is None and oldchk_path is None and chk_path is not None:
        MF.chkfile = chk_path
        MF.kernel()
    MF.analyze()
    MF.mulliken_meta_spin()





    '''else:
        try: MF.chkfile = workdir + inputdict['chkfile']
        except KeyError: pass'''
    #flipsite = inputdict["flipsite"]# numbering from 0 of atom indices
    #from pyscf.tools import molden
    #molden.from_scf(mf, workdir + "broken_symmetry_orbs.molden")

    #MF.analyze()
    '''
    MF = aimp_calc(CLUS_MOL, scfdict)
    #MF.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=CLUS_MOL.search_ao_label(['Ce.*']),power=0.2)
    MF.max_cycle = 3000
    MF.conv_tol = 1e-07
    if os.path.exists(MF.chkfile):
        print("Load from chk file.")
        MF.init_guess = 'chk'
        scfdat = chkfile.load(MF.chkfile,'scf')
        MF.e_tot = scfdat['e_tot']
        MF.mo_coeff = scfdat['mo_coeff']
        MF.mo_occ = scfdat['mo_occ']
        MF.mo_energy = scfdat['mo_energy']
        #MF.kernel()
    else:
        MF.init_guess = 'atom'
        print()
        print("Ready for MF.kernel().")
        MF.kernel()
    '''

print()

'''
from pyscf.tools import molden
with open('Ce' + '_imp_rohf_orbs.molden', 'w')as f1:
    molden.header(MF.mol, f1)
    molden.orbital_coeff(MF.mol, f1, MF.mo_coeff, ene=MF.mo_energy, occ=MF.mo_occ)


'''
# All-electron CASSCF+NEVPT2
#from embed_sim import myavas, sacasscf_mixer, siso

# by cuihx
# calculation for the NiO2\
# tackel with the difficult of open shell singlet and maybe fragment guess is a good choice 
# but a more practical and careful check is needed 
title= 'NiO2'
# firstly for the reactant 
# from the calculation from ORCA, a proper cluster is needed to get suitable electronic structure
#MF.analyze()
'''
title = 'Ce'
ncas, nelec, mo = myavas.avas(MF, ['Ce 4f','Ce 5d','Ce 6s'], minao=CLUS_MOL._basis['Ce'], threshold=0.5, openshell_option=2)
ncas=13
nelec=1
mycas = sacasscf_mixer.sacasscf_mixer(MF, ncas, nelec, statelis=[0, 13, 0])
mycas.kernel(mo)
Ha2cm = 219474.63
np.savetxt(title+'_cas_NO_SOC.txt',(mycas.fcisolver.e_states-np.min(mycas.fcisolver.e_states))*Ha2cm,fmt='%.6f')


#NVEPT2
ecorr = sacasscf_mixer.sacasscf_nevpt2(mycas, method='SC')
mycas.fcisolver.e_states = mycas.fcisolver.e_states + ecorr
np.savetxt(title+'_nevpt2.txt',ecorr)

Ha2cm = 219474.63
np.savetxt(title+'_opt.txt',(mycas.fcisolver.e_states-np.min(mycas.fcisolver.e_states))*Ha2cm,fmt='%.6f')


mysiso = siso.SISO(title, mycas, verbose=6).density_fit()
mysiso.kernel()
'''
