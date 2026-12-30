# User interface for Ab-initio Model Potential package

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from email.policy import default
#from turtle import home
from src.SCEI3 import AIMPEnvLoader, AIMP_RHF, AIMP_RKS, AIMP_ROHF, AIMP_ROKS, AIMP_UKS, AIMP_GKS, AIMP_ROHF
from src.pckit2 import OrganicPCLoader, PointChargeParams
from src.constraint_optimizer import ConstraintOptimizer
from src.EnvGenerator import XYZParser
from pyscf import gto, lib
from pyscf.tddft import TDA
from pyscf.tools.cubegen import orbital
import yaml, sys, getopt
import numpy as np
import basis_set_exchange as bse
from pyscf.lib import chkfile
from io import StringIO

Ha2eV = 27.211324570273

opts, args = getopt.getopt(sys.argv[1:], "i:f:")

for op, value in opts:
    if op == "-i": 
        workdir = value + "/"   # The working directory

# job.py 已将标准输出和报错写入各中心的 test.log
if not os.getenv('SCEI_LOG_STDOUT'):
    logf = open(workdir + 'log.out', 'w')
    sys.stdout = logf

inputdir = workdir + "input.yaml"
with open(inputdir, 'r') as f:
    inputdict = yaml.safe_load(f)
aimpdict = inputdict["aimp"]
clusterdict = inputdict["cluster"]
#add by ZhangTeng 2023.7.12
try: socdict = inputdict["soc"]
except KeyError: socdict = False

# Saving the interpolation results
qlst = []
gs_energy_lst = []
ex_energy_lst = []

#|ddm| as converge threshold for density matrix
DDM = 10
# ################################

# Load AIMP environment
try: aimpdir = workdir + aimpdict["dir"]
except KeyError: aimpdir = workdir + "aimp.xyz"
aimpdict['dir'] = aimpdir
aimpdict['workdir'] = workdir
AIMP_LOADER = AIMPEnvLoader(aimpdict,socdict)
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
try: verbose = inputdict["verbose"]
except KeyError: verbose = 3
try: cubes = inputdict["cube"]
except KeyError: cubes = -1
try: cluster_fake_name = clusterdict["cluster_fake_name"]
except KeyError: cluster_fake_name = False


def aimp_calc(CLUS_MOL, scfdict, interpolation=False):

    scftype = scfdict["calc"].upper()
    if socdict:
        if scftype in ['DFT', 'KS', 'RKS', 'TDDFT', 'TDKS']:
            try: xc = clusterdict['scf']['xc']
            except KeyError: xc = 'b3lyp'
            MF = AIMP_GKS(CLUS_MOL, AIMP_LOADER, xc=xc)
            MF.collinear = 'mcol'  
            dm = MF.get_init_guess()
            dm = dm.astype(np.complex128)
            dm = dm + 0j
            dm[0,:] += .1j
            dm[:,0] -= .1j
        else:
            raise NotImplementedError("Other tags have not been implemented yet!")

        if PCPARAM is not None: MF.addPCParam2(PCPARAM)
        MF.set_orthoreg_param(orthoreg)
    else:
        if scftype in ['HF', 'RHF', 'TDHF', 'TDAHF']:
            MF = AIMP_RHF(CLUS_MOL, AIMP_LOADER)
        elif scftype in ['ROHF']:
            MF = AIMP_ROHF(CLUS_MOL, AIMP_LOADER)
        elif scftype in ['DFT', 'KS', 'RKS', 'TDDFT', 'TDKS']:
            if spin == 0:
                try: xc = clusterdict['scf']['xc']
                except KeyError: xc = 'b3lyp'
                MF = AIMP_RKS(CLUS_MOL, AIMP_LOADER, xc=xc)
            else:
                try: xc = clusterdict['scf']['xc']
                except KeyError: xc = 'b3lyp'
                MF = AIMP_UKS(CLUS_MOL, AIMP_LOADER, xc=xc)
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
    MF.max_cycle = 50
    MF.level_shift = 1.5
    MF = MF.newton()
    if socdict:
        if os.path.exists(MF.chkfile):
            print("Load from chk file.")
            MF.init_guess = 'chk'
        MF.kernel(dm0=dm)
    elif os.path.exists(MF.chkfile):
        MF.conv_tol = 1e-13
        print("Load from chk file.")
        MF.init_guess = 'chk'
        MF.kernel()
    else:
        MF.init_guess = 'minao'
        print()
        print("Ready for MF.kernel().")
        MF.kernel()
    if interpolation: gs_energy_lst.append(MF.e_tot)
    dm1 =  MF.make_rdm1()
    MF = MF.undo_soscf()
    MF.kernel(dm0 = dm1)
    if 'TD' in scftype: # Do time-dependent calculation using Tam-dancoff approx
        MF = TDA(MF)
        try: 
            tdopt = scfdict['tdopt']
            for key in tdopt.keys():
                setattr(MF, key, tdopt[key])
        except KeyError: pass

        # checkpoint file for TDA method
        try: MF.chkfile = workdir + inputdict['chkfile']
        except KeyError: pass

        MF.kernel()
        if interpolation:
            ex_energy_lst.append(MF.e_tot + MF.e[0] / Ha2eV)

    return MF

def _loadtxt_auto(path):
    with open(path, "r") as f:
        head = "".join([next(f, "") for _ in range(5)])
    if "(" in head or "j" in head or "J" in head:
        with open(path, "r") as f:
            data = [line.replace("(", "").replace(")", "") for line in f]
        return np.loadtxt(StringIO("".join(data)), dtype=complex)
    return np.loadtxt(path)

def read_prev_outputs(name, basedir="."):
    out = {}

    p = os.path.join(basedir, f"MO_COEFF_{name}.txt")
    pa = os.path.join(basedir, f"MO_COEFF_{name}_alpha.txt")
    pb = os.path.join(basedir, f"MO_COEFF_{name}_beta.txt")
    if os.path.exists(pa) and os.path.exists(pb):
        out["mo_coeff_alpha"] = _loadtxt_auto(pa)
        out["mo_coeff_beta"] = _loadtxt_auto(pb)
    elif os.path.exists(p):
        out["mo_coeff"] = _loadtxt_auto(p)

    p = os.path.join(basedir, f"MO_ENERGY_{name}.txt")
    pa = os.path.join(basedir, f"MO_ENERGY_{name}_alpha.txt")
    pb = os.path.join(basedir, f"MO_ENERGY_{name}_beta.txt")
    if os.path.exists(pa) and os.path.exists(pb):
        out["mo_energy_alpha"] = np.loadtxt(pa)
        out["mo_energy_beta"] = np.loadtxt(pb)
    elif os.path.exists(p):
        out["mo_energy"] = np.loadtxt(p)

    p = os.path.join(basedir, f"E_TOT_{name}.txt")
    if os.path.exists(p):
        out["e_tot"] = float(np.atleast_1d(np.loadtxt(p))[0])

    pnpz = os.path.join(basedir, f"RDM_{name}.npz")
    if os.path.exists(pnpz):
        z = np.load(pnpz, allow_pickle=True)
        if "rdm_alpha" in z.files:
            out["rdm_alpha"] = z["rdm_alpha"]
        if "rdm_beta" in z.files:
            out["rdm_beta"] = z["rdm_beta"]
        if "rdm_total" in z.files:
            out["rdm_total"] = z["rdm_total"]
    else:
        pa = os.path.join(basedir, f"RDM_{name}_alpha.txt")
        pb = os.path.join(basedir, f"RDM_{name}_beta.txt")
        pt = os.path.join(basedir, f"RDM_{name}_total.txt")
        pr = os.path.join(basedir, f"RDM_{name}.txt")
        if os.path.exists(pa) and os.path.exists(pb):
            out["rdm_alpha"] = _loadtxt_auto(pa)
            out["rdm_beta"] = _loadtxt_auto(pb)
            out["rdm_total"] = _loadtxt_auto(pt) if os.path.exists(pt) else (out["rdm_alpha"] + out["rdm_beta"])
        elif os.path.exists(pr):
            out["rdm_total"] = _loadtxt_auto(pr)

    return out

def _safe_max_abs_diff(new_arr, old_arr):
    if old_arr is None:
        return np.nan
    newv = np.asarray(new_arr).ravel()
    oldv = np.asarray(old_arr).ravel()
    if newv.size != oldv.size:
        return np.nan
    return float(np.max(np.abs(newv - oldv)))

# AIMP Energy calculation
if inputdict["type"].upper() in ["GEO_OPT", "GEOM_OPT", "RELAX", "GEOMOPT", "ENERGY"]:
    try: clusterdir = workdir + clusterdict["dir"]
    except KeyError: clusterdir = workdir + "cluster.xyz"

    # added for custom basis sets in the NWChem format
    for basis in clusterdict["basis"]:
        if 'parse' in clusterdict["basis"][basis] or 'load' in clusterdict["basis"][basis]:
            clusterdict["basis"][basis] = eval(clusterdict["basis"][basis])

    CLUS_MOL = gto.M(atom=clusterdir, basis=clusterdict["basis"], 
    ecp=ecp, charge=clusterdict["charge"], spin=spin, verbose=verbose)
    if socdict:
        NELEC = CLUS_MOL.nelec[0] + CLUS_MOL.nelec[1]
    else:
        NELEC = CLUS_MOL.nelec[0]
    NAMELINE = np.loadtxt(clusterdir, skiprows=2, max_rows=1, dtype=str)
    if cluster_fake_name:
        NAME = cluster_fake_name
    else:
        NAME = NAMELINE[0]
    scfdict = clusterdict["scf"]
    MF = aimp_calc(CLUS_MOL, scfdict)
    if scfdict["calc"].upper() in ("HF", "RHF") and not MF.converged:
        raise RuntimeError("RHF did not converge")
    scftype = scfdict["calc"].upper()
    na, nb = CLUS_MOL.nelec
    spin_resolved = False

    if isinstance(MF.mo_coeff, (tuple, list)):
        spin_resolved = True
        MO_COEFF_A = MF.mo_coeff[0][:, :na]
        MO_COEFF_B = MF.mo_coeff[1][:, :nb]
        MO_ENERGY_A = np.asarray(MF.mo_energy[0])[:na]
        MO_ENERGY_B = np.asarray(MF.mo_energy[1])[:nb]
    elif scftype in ['ROHF', 'ROKS']:
        spin_resolved = True
        MO_COEFF_A = MF.mo_coeff[:, :na]
        MO_COEFF_B = MF.mo_coeff[:, :nb]
        MO_ENERGY_A = np.asarray(MF.mo_energy)[:na]
        MO_ENERGY_B = np.asarray(MF.mo_energy)[:nb]
    else:
        MO_COEFF = MF.mo_coeff[:, :NELEC]
        MO_ENERGY = np.asarray(MF.mo_energy)[:NELEC]

    RDM = MF.make_rdm1()
    E_TOT = MF.e_tot

    file_name_mo_coeff = 'MO_COEFF_' + NAME + '.txt'
    file_name_mo_energy = 'MO_ENERGY_' + NAME + '.txt'
    file_name_rdm = 'RDM_' + NAME + '.txt'
    file_name_etot = 'E_TOT_' + NAME + '.txt'

    prev = read_prev_outputs(NAME)

    if spin_resolved:
        MO_ENERGY_CUR = np.concatenate((np.asarray(MO_ENERGY_A).ravel(), np.asarray(MO_ENERGY_B).ravel()))
        if "mo_energy_alpha" in prev and "mo_energy_beta" in prev:
            MO_ENERGY_OLD = np.concatenate((
                np.asarray(prev["mo_energy_alpha"]).ravel(),
                np.asarray(prev["mo_energy_beta"]).ravel()
            ))
        else:
            MO_ENERGY_OLD = prev.get("mo_energy", None)
    else:
        MO_ENERGY_CUR = MO_ENERGY
        if "mo_energy_alpha" in prev and "mo_energy_beta" in prev:
            MO_ENERGY_OLD = np.concatenate((
                np.asarray(prev["mo_energy_alpha"]).ravel(),
                np.asarray(prev["mo_energy_beta"]).ravel()
            ))
        else:
            MO_ENERGY_OLD = prev.get("mo_energy", None)

    if np.asarray(RDM).ndim == 3 and np.asarray(RDM).shape[0] == 2:
        RDM_TOTAL = np.asarray(RDM[0]) + np.asarray(RDM[1])
    else:
        RDM_TOTAL = np.asarray(RDM)

    if "rdm_total" in prev:
        RDM_OLD_TOTAL = np.asarray(prev["rdm_total"])
    elif "rdm_alpha" in prev and "rdm_beta" in prev:
        RDM_OLD_TOTAL = np.asarray(prev["rdm_alpha"]) + np.asarray(prev["rdm_beta"])
    else:
        RDM_OLD_TOTAL = None

    d_mo_e_max = _safe_max_abs_diff(MO_ENERGY_CUR, MO_ENERGY_OLD)
    d_e_tot = E_TOT - prev.get("e_tot", np.nan)
    if RDM_OLD_TOTAL is None or RDM_TOTAL.shape != RDM_OLD_TOTAL.shape:
        ddm = np.nan
    else:
        ddm = np.linalg.norm(RDM_TOTAL - RDM_OLD_TOTAL)

    #Output threhold results in one file
    np.savetxt('threhold.txt', [d_mo_e_max, d_e_tot, ddm])

    #Output new results
    if spin_resolved:
        np.savetxt(file_name_mo_coeff.replace('.txt', '_alpha.txt'), MO_COEFF_A)
        np.savetxt(file_name_mo_coeff.replace('.txt', '_beta.txt'), MO_COEFF_B)
        np.savetxt(file_name_mo_energy.replace('.txt', '_alpha.txt'), MO_ENERGY_A)
        np.savetxt(file_name_mo_energy.replace('.txt', '_beta.txt'), MO_ENERGY_B)
    else:
        np.savetxt(file_name_mo_coeff, MO_COEFF)
        np.savetxt(file_name_mo_energy, MO_ENERGY)

    np.savetxt(file_name_etot, np.array([E_TOT]))

    rdm_arr = np.asarray(RDM)
    if rdm_arr.ndim == 3 and rdm_arr.shape[0] == 2:
        rdm_a = rdm_arr[0]
        rdm_b = rdm_arr[1]
        rdm_t = rdm_a + rdm_b
        np.savetxt(file_name_rdm.replace('.txt', '_alpha.txt'), rdm_a)
        np.savetxt(file_name_rdm.replace('.txt', '_beta.txt'), rdm_b)
        np.savetxt(file_name_rdm.replace('.txt', '_total.txt'), rdm_t)
        np.savetxt(file_name_rdm, rdm_t)
        np.savez(file_name_rdm.replace('.txt', '.npz'),
                 rdm_alpha=rdm_a, rdm_beta=rdm_b, rdm_total=rdm_t,
                 scftype=scftype, nao=rdm_a.shape[0])
    else:
        np.savetxt(file_name_rdm, rdm_arr)
        np.savez(file_name_rdm.replace('.txt', '.npz'),
                 rdm_total=rdm_arr, scftype=scftype, nao=rdm_arr.shape[0])

    # Visualizing orbitals
    if cubes!= -1:
        for cube in cubes:
            cube_name = str(cube)
            coeff = MF.mo_coeff[:,cube]
            orbital(CLUS_MOL, 'orbital'+cube_name+'.cube', coeff)

# Geometry Optimization
#add by ZhangTeng 2024.4.10
if inputdict['type'].upper() in ["GEO_OPT", "GEOM_OPT", "RELAX", "GEOMOPT"]:
    optdict = inputdict["geomopt"]
    try: constraint = optdict["constraint"]
    except KeyError: constraint = False
    try: 
        td_state = optdict["td_state"]
        scanner = MF.nuc_grad_method().as_scanner(state=td_state)
    except KeyError:
        scanner = MF.nuc_grad_method().as_scanner()
    if constraint:
        params = {"constraints": "constraints.txt",}  
        OPT = MF.Gradients().optimizer(solver='geomeTRIC')
        OPT.kernel(params)
    else:
        OPT = scanner.optimizer(); OPT.kernel()
    optmol = OPT.mol
    optmol.tofile(workdir + optdict["xyzdir"], format="xyz")


# Interpolation
if inputdict["type"].upper() in ['INTERPOLATION']:
    interdict = inputdict["interpolation"]
    try: ngrid = interdict["ngrid"]
    except KeyError: ngrid = 25
    scfdict = clusterdict["scf"]
    xlst = np.linspace(-1, 2, ngrid)
    gsdir, exdir = interdict["xyzdir"]
    gs = XYZParser(file=workdir + gsdir)
    ex = XYZParser(file=workdir + exdir)
    delta = gs + ex * (-1)
    dQ = delta.calc_dQ()
    for x in xlst:
        q = dQ * x
        qlst.append(q)
        molparser = gs * (1. - x) + ex * x
        CLUS_MOL = gto.M(atom=molparser.__str__(), basis=clusterdict["basis"], 
        ecp=ecp, charge=clusterdict["charge"], spin=spin)
        aimp_calc(CLUS_MOL, scfdict=scfdict, interpolation=True)
    
    q_and_gs = np.array([qlst, gs_energy_lst])
    e_tda = np.array(ex_energy_lst).T
    totlst = np.vstack((q_and_gs, e_tda))
    np.savetxt(workdir + interdict["outdir"], totlst)

# close log file
if not os.getenv('SCEI_LOG_STDOUT'):
    logf.close()
