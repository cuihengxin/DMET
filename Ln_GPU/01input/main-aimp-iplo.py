import sys, os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,root)
sys.path.insert(0,os.path.join(root,'AIMP-main'))
sys.path.append(os.path.join(root,'vendor'))
os.environ.setdefault('AIMP_DEVICE', 'gpu')
os.environ.setdefault('AIMP_BATCH', '16')
from src.AIMP3_DMET_SCEI import AIMPEnvLoader, AIMP_RHF, AIMP_RKS, AIMP_ROHF, AIMP_ROKS, AIMP_CAHF
from src.pckit2 import OrganicPCLoader, PointChargeParams
from src.EnvGenerator import XYZParser
from pyscf import gto, lib, scf, ao2mo, lo
from pyscf.lib import chkfile
from pyscf.lib import logger
import yaml, argparse
import numpy as np
from embed_sim import cahf, rdiis, siso, gpu as sacasscf_mixer
from embed_sim.dmet_gpu import GPUDFSSDMET
import basis_set_exchange as bse
from functools import reduce
from pyscf.tools import molden
import scipy
import h5py
import time

Ha2eV = 27.211324570273

parser = argparse.ArgumentParser()
parser.add_argument('-i', default='.')
os.chdir(parser.parse_args().i)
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
    print(scftype)

    if scftype in ['HF', 'RHF', 'TDHF', 'TDAHF']:
        MF = sacasscf_mixer.density_fit(AIMP_RHF(CLUS_MOL, AIMP_LOADER))
    elif scftype in ['ROHF']:
        MF = sacasscf_mixer.density_fit(AIMP_ROHF(CLUS_MOL, AIMP_LOADER))
    elif scftype in ['CAHF']:
        MF = AIMP_CAHF(CLUS_MOL, AIMP_LOADER).x2c().density_fit()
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

    if not getattr(MF, "with_df", None):
        raise ValueError("GPU DF-DMET requires a density-fitted reference")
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
    # rdiis_ref = np.diag([int(x in CLUS_MOL.search_ao_label(['Ce.*'])) for x in range(MF.get_ovlp().shape[0])])
    #MF.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=CLUS_MOL.search_ao_label(['Ce.*']),power=0.2)
    # rdiis.tag_rdiis_(MF,reg='dS',imp_inds=CLUS_MOL.search_ao_label(['Ce.*']),power=0.2)
    MF.max_cycle = 3000
    MF.conv_tol = 1e-7
    hcore = MF.get_hcore()
    MF.get_hcore = lambda mol=None: hcore
    if MF.chkfile and os.path.exists(MF.chkfile):
        print("Load from chk file.")
        MF.init_guess = 'chk'
        scfdat = chkfile.load(MF.chkfile,'scf')
        MF.e_tot = scfdat['e_tot']
        MF.mo_coeff = scfdat['mo_coeff']
        MF.mo_occ = scfdat['mo_occ']
        MF.mo_energy = scfdat['mo_energy']
        MF.kernel(MF.make_rdm1())
    else:
        MF.init_guess = 'atom'
        print()
        print("Ready for MF.kernel().")
        MF.kernel()

print()
print("Enter to AO-DMET procedure.")
if not MF.converged:
    raise RuntimeError("Unconverged cluster SCF")
title = 'Ce'

imp_inds = CLUS_MOL.search_ao_label(['Ce.*'])
thres = 1e-12

mydmet = GPUDFSSDMET(MF, title=title, imp_idx=imp_inds, threshold=thres, es_natorb=False, with_df=MF.with_df)
mydmet.build(restore_imp=True)
es_mf = mydmet.es_mf
if not es_mf.converged:
    raise RuntimeError("Unconverged embedded SCF")
print("DMET dimensions", CLUS_MOL.nao, "->", mydmet.nes)
ncas, nelec, es_mo = mydmet.avas(['Ce 4f','Ce 5d'], minao=CLUS_MOL._basis['Ce'], threshold=0.5, openshell_option=2)
if (ncas, nelec) != (12, 1):
    raise ValueError(f"Ce 4f/5d expected (12, 1), AVAS returned {(ncas, nelec)}")

t_program_start1 = time.perf_counter()
es_cas = sacasscf_mixer.sacasscf_mixer(es_mf, ncas, nelec)
es_cas.kernel(es_mo)
print("type(MF.with_df_cderi)")
print(type(MF.with_df._cderi))
Ha2cm = 219474.63
np.savetxt(title+'_cas_NO_SOC.txt',(es_cas.fcisolver.e_states-np.min(es_cas.fcisolver.e_states))*Ha2cm,fmt='%.6f')
t_program_end1 = time.perf_counter()

t_program_start2 = time.perf_counter()
#===================PT2========================
es_ecorr = sacasscf_mixer.sacasscf_nevpt2(es_cas, method='SC')
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + es_ecorr
#===================PT2========================
Ha2cm = 219474.63
np.savetxt(mydmet.title+'_opt.txt',(es_cas.fcisolver.e_states-np.min(es_cas.fcisolver.e_states))*Ha2cm,fmt='%.6f')
t_program_end2 = time.perf_counter()

total_cas = mydmet.total_cas(es_cas)
mysiso = siso.SISO(title, total_cas, verbose=6, soc_method="df_gpu")
mysiso.kernel()

total_time1 = t_program_end1 - t_program_start1
total_time2 = t_program_end2 - t_program_start2
print(f"SA-CASSCF wall time: {total_time1:.6f} s")
print(f"SC-NEVPT2 wall time:        {total_time2:.6f} s")

with open(title + "_timing.txt", "w") as f:
    f.write(
        f"SA-CASSCF wall time: "
        f"{total_time1:.6f} s\n"
    )
    f.write(
        f"SC-NEVPT2 wall time: "
        f"{total_time2:.6f} s\n"
    )