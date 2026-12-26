"""python main_shells.py -i input_file.yaml --shells 2 --cutoffs Co-O=2.3
Distances in Angstrom. YAML alternatives: nShells: 2, bondCutoffs: {Co-O: 2.3}.
Optional shellTolerance (0.05), seed (42), validationPerAtom (8).
Run in a separate output directory for each shell. POSCAR is relative to YAML.
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import yaml
from ase.io import read
from ase.neighborlist import neighbor_list
from ase.units import Bohr
from scipy.spatial.distance import cdist

from fitting_ewald.constant_calcmad import coef_pot
from fitting_ewald.exact_potential import formal_charges
from fitting_ewald.potential_fitting import PotentialFitOnlyCharges


def partition(mol, cfg, charges):
    symbols = np.array(mol.get_chemical_symbols())
    centers = np.flatnonzero(symbols == cfg['cAtom'])
    index = cfg['cAtomIndex']
    if not 1 <= index <= len(centers):
        raise ValueError('Invalid cAtomIndex (one-based)')
    center = centers[index - 1]
    cuts = cfg['bondCutoffs']
    radius = cfg['rAIMP']
    count = cfg['nShells']
    tol = cfg.get('shellTolerance', 0.05)
    if not isinstance(count, int) or count < 1 or tol < 0 or not cuts or min(cuts.values()) <= 0:
        raise ValueError('Check nShells, shellTolerance and bondCutoffs')
    # Build coordination in the parent cell before truncating any sphere.
    bonds = [[] for _ in mol]
    i, j, shifts, distances = neighbor_list('ijSd', mol, max(cuts.values()))
    for a, b, shift, d in zip(i, j, shifts, distances):
        pair = f'{symbols[a]}-{symbols[b]}'
        if charges[a] > 0 > charges[b] and d <= cuts.get(pair, 0):
            bonds[a].append((b, shift))

    frac = mol.get_scaled_positions()
    origin = frac[center]
    # Each key contains the basis index and three integer image coordinates.
    sites = {}
    bounds = np.ceil(cfg['rSurface'] * np.linalg.norm(mol.cell.reciprocal(), axis=1)).astype(int)
    for grid in np.ndindex(*(2 * bounds + 1)):
        shift = np.array(grid) - bounds
        xyz = (frac - origin + shift) @ mol.cell
        dist = np.linalg.norm(xyz, axis=1)
        for a in np.flatnonzero(dist < cfg['rSurface']):
            sites[(a, *shift)] = (dist[a], xyz[a])
    ordered = sorted(sites, key=lambda k: sites[k][0])
    shells = []
    for key in ordered:
        d = sites[key][0]
        if charges[key[0]] <= 0 or d >= radius:
            continue
        if not shells or d - sites[shells[-1][0]][0] > tol:
            shells.append([])
        shells[-1].append(key)
    if len(shells) < count or sites[shells[count-1][0]][0] + tol >= radius:
        raise ValueError('Increase rAIMP to include all requested shells')
    qm = set()
    for number, shell in enumerate(shells[:count], 1):
        print('Shell', number, 'distance (Å)', sites[shell[0]][0], sites[shell[-1]][0])
        for key in shell:
            a = key[0]
            if not bonds[a]:
                raise ValueError(f'Missing coordination for {symbols[a]} at {key}')
            qm.add(key)
            for b, delta in bonds[a]:
                ligand = (b, *(np.array(key[1:]) + delta))
                if ligand not in sites or sites[ligand][0] >= radius:
                    raise ValueError(f'Increase rAIMP to cover ligand {ligand}')
                qm.add(ligand)
            print(symbols[a], key, 'CN', len(bonds[a]))
    groups = [[], [], [], []]
    for key in ordered:
        d = sites[key][0]
        if key in qm:
            groups[0].append(key)
        elif d < radius:
            groups[1].append(key)
        elif d < cfg['rChgs']:
            groups[2].append(key)
        else:
            groups[3].append(key)
    return origin, [(symbols[[k[0] for k in group]], np.array([sites[k][1] for k in group]).reshape(-1, 3),
                     charges[[k[0] for k in group]]) for group in groups]


def ewald(mol, charges, points):
    exe = Path(__file__).resolve().with_name('calcmad')
    with open('calcmad.in', 'w') as out:
        print(' 3D1     Ewald ', file=out)
        print('1 0.0 1.0E-12 1', file=out)
        print(*(mol.cell.lengths() / Bohr), file=out)
        print(*mol.cell.angles(), file=out)
        print(len(mol), file=out)
        for atom, frac, q in zip(mol, mol.get_scaled_positions(), charges):
            print(atom.symbol, *frac, q, 0, 0, file=out)
        print(len(points), file=out)
        np.savetxt(out, points)
        print(file=out)
    subprocess.run([exe, 'calcmad.in', 'calcmad.log'], check=True)
    return np.loadtxt('calcmad.log', skiprows=3, usecols=0, ndmin=1)


def fit(mol, origin, groups, cfg):
    qm = groups[0][1]
    fixed = np.vstack([g[1] for g in groups[:3]])
    q = np.concatenate([g[2] for g in groups[:3]])
    surface = groups[3][1]
    if not len(surface):
        raise ValueError('No surface charges. Increase rSurface')
    rng = np.random.default_rng(cfg.get('seed', 42))
    per_atom = cfg.get('validationPerAtom', 8)
    if per_atom < 1:
        raise ValueError('validationPerAtom must be positive')
    m = max(cfg['num_sites'], 2 * len(surface), len(qm))
    # Sample local volumes without approaching a lattice singularity.
    centers = np.vstack((qm[np.arange(m) % len(qm)], np.repeat(qm, per_atom, axis=0)))
    points = np.empty_like(centers)
    pending = np.arange(len(points))
    for _ in range(100):
        directions = rng.normal(size=(len(pending), 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        trial = centers[pending] + directions * rng.uniform(0.25, 0.95, (len(pending), 1))
        good = np.linalg.norm(trial, axis=1) < cfg['rChgs'] - 0.15
        points[pending] = trial
        pending = pending[~good]
        if not len(pending):
            break
    else:
        raise ValueError('Increase rChgs for sampling')
    bulk = np.array([formal_charges[s] for s in mol.get_chemical_symbols()])
    target = ewald(mol, bulk, (origin + points @ np.linalg.inv(mol.cell)) % 1)
    for start in range(0, len(points), 64):
        block = slice(start, start + 64)
        target[block] -= (coef_pot / cdist(points[block], fixed)) @ q
    matrix = coef_pot / cdist(points, surface)
    model = PotentialFitOnlyCharges.__new__(PotentialFitOnlyCharges)
    model.m, model.n = m, len(surface)
    model._model_build = lambda: None
    model.A, model.b = matrix[:m], target[:m]
    model.run_fit()
    error = (matrix[m:] @ model.surf_chgs - target[m:]).reshape(len(qm), per_atom)
    radii = np.linalg.norm(qm, axis=1)
    for label, values in [('all', error), ('center', error[radii <= radii.min()+0.05]),
                          ('outer', error[radii >= radii.max()-0.05])]:
        print(label, 'validation RMSE / max (V)', np.sqrt(np.mean(values**2)), np.max(abs(values)))
    return model.surf_chgs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', type=Path, required=True)
    parser.add_argument('--shells', type=int)
    parser.add_argument('--cutoffs', nargs='+', help='Co-O=2.3 Ni-O=2.3')
    parser.add_argument('--cut-only', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.i.read_text())
    if args.shells is not None:
        cfg['nShells'] = args.shells
    if args.cutoffs:
        cfg['bondCutoffs'] = {k: float(v) for k, v in (x.split('=') for x in args.cutoffs)}
    if not 0 < cfg['rAIMP'] < cfg['rChgs'] < cfg['rSurface']:
        parser.error('Require 0 < rAIMP < rChgs < rSurface')
    mol = read(args.i.parent / cfg['poscarfile'])
    mol.wrap(eps=0)
    charges = np.array([formal_charges[s] for s in mol.get_chemical_symbols()])
    if abs(charges.sum()) > 1e-8:
        raise ValueError('Check formal_charges: parent cell must be neutral')
    origin, groups = partition(mol, cfg, charges)
    print('QM formal charge', groups[0][2].sum())
    if not args.cut_only:
        fitted = fit(mol, origin, groups, cfg)
        np.savetxt('surfaceCharges.dat', fitted)
    for name, (labels, xyz, _) in zip(['cluster', 'aimp', 'rawChgs', 'surfChgs'], groups):
        with open(name + '.xyz', 'w') as out:
            print(len(labels), file=out)
            print('Coordinates relative to center (Angstrom)', file=out)
            for label, pos in zip(labels, xyz):
                print(label, *pos, file=out)
    np.savetxt('rawCharges.dat', groups[2][2])


if __name__ == '__main__':
    main()
