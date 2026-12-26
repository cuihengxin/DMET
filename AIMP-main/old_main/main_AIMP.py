import ast
import os
import sys
from importlib import import_module

import yaml
from pyscf import gto, scf
from src.pckit2 import OrganicPCLoader, PointChargeParams

sys.path.extend(['/data/home/cuihx/pyscf_learn/LAMP_emb/',
                 '/data/home/cuihx/pyscf_learn/pyAutoMR/'])


# Load input.yaml
workdir = "./"
inputdir = sys.argv[1] if len(sys.argv) > 1 else workdir + "input.yaml"
with open(inputdir, "r", encoding="utf-8") as f:
    inputdict = yaml.safe_load(f)
os.chdir(os.path.dirname(os.path.abspath(inputdir)))
aimpdict = inputdict["aimp"]
clusterdict = inputdict["cluster"]

# Load AIMP environment
module = inputdict.get('backend', 'src')
if module not in ('src', 'chx'):
    raise ValueError('backend must be src or chx')
backend = import_module(module + '.AIMP3_DMET_SCEI')

aimpdict.setdefault('dir', 'aimp.xyz')
aimpdict['workdir'] = './'
AIMP_LOADER = backend.AIMPEnvLoader(aimpdict)
orthoreg = aimpdict.get('orthoreg', 0)

# Load Point Charge Environment
PCPARAM = None
if "pointcharge" in inputdict and inputdict["pointcharge"] is not None:
    pcdict = inputdict["pointcharge"]
    rawxyz = pcdict.get('rawxyzdir', 'rawChgs.xyz')
    if pcdict.get('organic', False):
        loader = OrganicPCLoader(dict(aimpdict, dir=rawxyz))
        raw = loader.make_param()
    else:
        raw = PointChargeParams(rawxyz, pcdict.get('rawchgdir', 'rawCharges.dat'))

    surf = PointChargeParams(pcdict.get('surfxyzdir', 'surfChgs.xyz'),
                             pcdict.get('surfchgdir', 'surfaceCharges.dat'))
    PCPARAM = raw + surf


def load_basis(basis):
    # 兼容旧输入中的 gto.basis.parse(...) 和 gto.basis.load(...)
    if not isinstance(basis, dict):
        return basis
    result = basis.copy()
    for atom, value in basis.items():
        if not isinstance(value, str) or not value.startswith(('gto.', 'bse.', 'basis.')):
            continue
        import basis_set_exchange as bse
        functions = {'gto.basis.parse': gto.basis.parse, 'gto.basis.load': gto.basis.load,
                     'basis.parse': gto.basis.parse, 'basis.load': gto.basis.load,
                     'bse.get_basis': bse.get_basis}
        call = ast.parse(value, mode='eval').body
        func = functions[ast.unparse(call.func)]
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        result[atom] = func(*args, **kwargs)
    return result


def atom_indices(raw):
    if isinstance(raw, (int, float)):
        return [int(raw)]
    if not isinstance(raw, str):
        return list(raw)

    indices = []
    for part in raw.split(','):
        if '-' in part:
            start, end = map(int, part.split('-'))
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(part))
    return indices


def aimp_calc(CLUS_MOL, scfdict):

    scftype = scfdict["calc"].upper()
    xc = scfdict.get("xc", "b3lyp")
    if scftype in ("RHF", "RKS") and CLUS_MOL.spin:
        raise ValueError(f"{scftype} requires spin=0. Use ROHF/ROKS or UHF/UKS.")

    if scftype == "RHF":
        MF = backend.AIMP_RHF(CLUS_MOL, AIMP_LOADER)
    elif scftype == "ROHF":
        MF = backend.AIMP_ROHF(CLUS_MOL, AIMP_LOADER)
    elif scftype == "UHF":
        MF = backend.AIMP_UHF(CLUS_MOL, AIMP_LOADER)
    elif scftype == "RKS":
        MF = backend.AIMP_RKS(CLUS_MOL, AIMP_LOADER, xc=xc)
    elif scftype == "ROKS":
        MF = backend.AIMP_ROKS(CLUS_MOL, AIMP_LOADER, xc=xc)
    elif scftype == "UKS":
        MF = backend.AIMP_UKS(CLUS_MOL, AIMP_LOADER, xc=xc)
    else:
        raise ValueError(f"Unknown SCF method: {scftype}")

    MF.set_orthoreg_param(orthoreg)
    if PCPARAM is not None:
        MF.addPCParam2(PCPARAM)
    if scfdict.get('imp_labels'):
        from embed_sim import rdiis
        imp_idx = CLUS_MOL.search_ao_label(scfdict['imp_labels'])
        if not len(imp_idx):
            raise ValueError('imp_labels did not match any AO')
        MF.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=imp_idx, power=0.2)
    MF.max_cycle = scfdict.get('max_cycle', 3000)
    MF.conv_tol = float(scfdict.get('conv_tol', 1e-7))
    MF.level_shift = scfdict.get('level_shift', 0.0)
    return MF


def run_scf(MF, dm, chkfile, scfdict):
    if chkfile:
        MF.chkfile = chkfile
    print(f'Running {type(MF).__name__}, spin = {MF.mol.spin}')
    MF.kernel(dm0=dm)
    MF.analyze()
    if scfdict.get('mulliken_spin'):
        MF.mulliken_meta_spin()
    if not MF.converged:
        raise RuntimeError(f'{type(MF).__name__} did not converge')
    return MF.make_rdm1()


def fragment_guess(CLUS_MOL, clusterdict):
    from embed_sim import fragment_init_guess

    fragments = []
    for item in clusterdict['fragments']:
        frag = ast.literal_eval(item) if isinstance(item, str) else item.copy()
        frag['atom_indices'] = atom_indices(frag['atom_indices'])
        fragments.append(frag)

    new_mol, dm, _, _ = fragment_init_guess.init_guess_by_fragment(
        CLUS_MOL, clusterdict.get('dir', 'cluster.xyz'), fragments,
        basis=clusterdict['basis'], spin=CLUS_MOL.spin, charge=CLUS_MOL.charge)

    scfdict = dict(clusterdict['scf'])
    scfdict.update(level_shift=2.5, conv_tol=1e-2)
    scfdict.update(clusterdict.get('fragment_scf', {}))
    scftype = scfdict.get('guess_calc', 'ROHF')
    newmf = aimp_calc(new_mol, dict(scfdict, calc=scftype))
    dm_new = run_scf(newmf, dm, 'fragment_guess.chk', scfdict)
    return scf.addons.project_dm_nr2nr(new_mol, dm_new, CLUS_MOL)


# Load cluster molecule
clusterdict['basis'] = load_basis(clusterdict['basis'])
scfdict = clusterdict['scf'].copy()
calc = scfdict['calc'].upper()
job = inputdict['type'].upper()
broken = job in ('BROKEN_SYM', 'CCSD')
staged = broken or job in ('COSP', 'COTS')
if job not in ('ENERGY', 'SP', 'GEO_OPT', 'GEOM_OPT', 'RELAX', 'GEOMOPT',
               'BROKEN_SYM', 'CCSD', 'COSP', 'COTS'):
    raise ValueError(f'Unknown type: {job}')

spin = clusterdict.get('spin', 0)
CLUS_MOL = gto.M(atom=clusterdict.get('dir', 'cluster.xyz'), basis=clusterdict['basis'],
            ecp=clusterdict.get('ecp', {}), charge=clusterdict['charge'], spin=spin, verbose=4)
TARGET_MOL = CLUS_MOL.copy()
TARGET_MOL.spin = scfdict.get('target_spin', CLUS_MOL.nelectron % 2 if broken else spin)
final = scfdict.get('final_calc', calc).upper()
if staged:
    scfdict.setdefault('level_shift', 1.0)
    scfdict.setdefault('conv_tol', 1e-6)

# Restart from the final state, or prepare a fresh high-spin guess.
oldchk = inputdict.get('oldchkfile')
chk = inputdict.get('chkfile')
if not staged and not oldchk and chk and os.path.isfile(chk):
    oldchk = chk
MF = aimp_calc(TARGET_MOL, dict(scfdict, calc=final))
dm = None
if oldchk:
    if not os.path.isfile(oldchk):
        raise FileNotFoundError(oldchk)
    print('Restart from', oldchk)
    dm = MF.init_guess_by_chkfile(oldchk)
elif staged or 'small_mol_chk' in clusterdict:
    if 'small_mol_chk' in clusterdict:
        small = clusterdict['small_mol_chk']
        dm = scf.uhf.init_guess_by_chkfile(CLUS_MOL, small['chkfile'], project=True)
    elif 'fragments' in clusterdict:
        dm = fragment_guess(CLUS_MOL, clusterdict)

    # High-spin SCF and spin flip
    if staged:
        high = dict(scfdict, conv_tol=1e-4, level_shift=0.0)
        high.update(clusterdict.get('highspin_scf', {}))
        scftype = {'TDUHF': 'UHF', 'RKS': 'ROKS', 'RHF': 'ROHF'}.get(calc, calc)
        if scftype == 'ROKS':
            hf = aimp_calc(CLUS_MOL, dict(high, calc="ROHF"))
            dm = run_scf(hf, dm, 'highspin_rohf.chk', high)
        mf_high = aimp_calc(CLUS_MOL, dict(high, calc=scftype))
        dm = run_scf(mf_high, dm, 'highspin_' + scftype.lower() + '.chk', high)

        if scfdict.get('flip', broken):
            from automr import guess
            if scftype not in ('UHF', 'UKS') or final not in ('UHF', 'UKS'):
                raise ValueError('Spin flip requires UHF/UKS for both high and final SCF')
            sites = atom_indices(clusterdict['flipsite'])
            print('Flip spin on sites', sites)
            mf_bs = guess._flipspin(mf_high, highspin=spin, flipstyle='site',
                                    site=sites, loc='boys', cycle=100, dm=dm)
            dm = mf_bs.make_rdm1()

# Final AIMP energy calculation
run_scf(MF, dm, chk, scfdict)

# Post-SCF calculation
post = scfdict.get('post_scf', 'UCCSD' if job == 'CCSD' else 'NONE').upper()
if post == 'UCCSD':
    from pyscf import cc
    if final not in ('UHF', 'UKS'):
        raise ValueError('UCCSD requires UHF or UKS')
    mycc = cc.UCCSD(MF)
    mycc.max_cycle = 1000
    mycc.conv_tol = 1e-6
    mycc.chkfile = 'ccsd.chk'
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError('UCCSD did not converge')
elif post != 'NONE':
    raise ValueError(f'Unknown post_scf: {post}')
