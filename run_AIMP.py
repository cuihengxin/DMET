import sys
from datetime import datetime
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml


# Load input.yaml
DMET = Path(__file__).resolve().parent
AIMP = DMET / 'AIMP-main'
generator = DMET / 'AIMPModelGenerator-main' / 'main.py'
inputdir = Path(sys.argv[1] if len(sys.argv) > 1 else 'run_AIMP.yaml').resolve()
with open(inputdir, 'r') as f:
    inputdict = yaml.safe_load(f)

workdir = inputdir.parent / inputdict['workdir']
sceidir = workdir / 'SCEI'
centers = inputdict['scei']
finaldir = inputdir.parent / inputdict['cluster']
max_cycle = inputdict.get('max_cycle', 30)
tol = np.array([inputdict['mo_tol'], inputdict['energy_tol'], inputdict['rdm_tol']])
if not centers or max_cycle < 2 or not np.all(np.isfinite(tol) & (tol > 0)):
    raise ValueError('Check scei, max_cycle and convergence thresholds')


def restart(folder):
    if folder.exists():
        if not (folder / 'started').exists():
            raise FileExistsError(f'Choose a new workdir to protect existing files: {folder}')
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        folder.rename(folder.with_name(folder.name + '_failed_' + stamp))
    folder.mkdir(parents=True)
    (folder / 'started').touch()


def run(script, folder, *args):
    print('Running', script.name, folder, flush=True)
    with open(folder / (script.stem + '.out'), 'w') as log:
        subprocess.run([sys.executable, str(script), *args], cwd=folder,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


# Build cluster, AIMP and point charges
def build_model(source, folder):
    shutil.copyfile(source / 'input.yaml', folder / 'input.yaml')
    files = ['cluster.xyz', 'aimp.xyz', 'rawChgs.xyz', 'rawCharges.dat',
             'surfChgs.xyz', 'surfaceCharges.dat']
    if (source / 'input_file.yaml').exists():
        with open(source / 'input_file.yaml') as f:
            model = yaml.safe_load(f)
        model['poscarfile'] = str((source / model['poscarfile']).resolve())
        with open(folder / 'input_file.yaml', 'w') as f:
            yaml.safe_dump(model, f, sort_keys=False)
        run(generator, folder, '-i', 'input_file.yaml')
    else:
        for name in files:
            if (source / name).is_file():
                shutil.copyfile(source / name, folder / name)
    for name in files[:2]:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)


def copy_mo(previous, folder):
    for atom, source in previous.items():
        for prefix in ['MO_COEFF_', 'MO_ENERGY_']:
            name = prefix + atom + '.txt'
            shutil.copyfile(source / name, folder / name)


# SCEI: 01/01Y, 01/02Al, 01/03O, ...
if len({Path(name).name for name in centers.values()}) != len(centers):
    raise ValueError('Each SCEI center needs a different folder name')
previous = {}
for cycle in range(1, max_cycle + 1):
    step = sceidir / f'{cycle:02d}'
    current = {}
    converged = cycle > 1
    for atom, dirname in centers.items():
        source = inputdir.parent / dirname
        folder = step / source.name
        current[atom] = folder
        done = folder / 'finished'
        if not done.exists():
            # Only reuse results from a completed calculation.
            restart(folder)
            if cycle == 1:
                build_model(source, folder)
                run(AIMP / 'SCEI_w.py', folder, '-i', './')
            else:
                shutil.copytree(previous[atom], folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
                    'started', 'finished', 'threhold.txt', '*.out', 'log.out', 'MO_*.txt'))
                copy_mo(previous, folder)
                run(AIMP / 'SCEI_r_w.py', folder, '-i', './')

        for prefix in ['MO_COEFF_', 'MO_ENERGY_', 'RDM_', 'E_TOT_']:
            result = folder / (prefix + atom + '.txt')
            if not result.stat().st_size:
                raise ValueError(f'Empty result: {result}')
        if cycle > 1:
            diff = np.loadtxt(folder / 'threhold.txt')
            if diff.shape != (3,) or not np.isfinite(diff).all():
                raise ValueError(f'Invalid SCEI differences in {folder}')
            print(f'{cycle:02d} {atom}  dMO = {diff[0]:.4e}  dE = {diff[1]:.4e}  dDM = {diff[2]:.4e}')
            if not np.all(np.abs(diff) <= tol):
                converged = False
        done.touch()

    # Update all environment orbitals together
    previous = current
    if converged:
        print('SCEI converged at cycle', cycle)
        break
else:
    sys.exit('SCEI did not converge. Increase max_cycle to continue.')


# AIMP calculation
folder = workdir / finaldir.name
if not (folder / 'finished').exists():
    restart(folder)
    build_model(finaldir, folder)
    copy_mo(previous, folder)
    run(AIMP / 'main_AIMP.py', folder, 'input.yaml')
    (folder / 'finished').touch()
print('AIMP calculation finished:', folder)
