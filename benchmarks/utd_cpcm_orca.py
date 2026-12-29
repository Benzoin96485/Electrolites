"""Replay unrestricted ORCA LR-C-PCM calculations and read spin density matrices."""
import argparse
from contextlib import contextmanager, nullcontext
import re
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .utd_population import DATA as VACUUM

ARCHIVE = Path(__file__).with_name('data')/'utd_cpcm_orca7.npz'
PROBE_ARCHIVE = ARCHIVE.with_name('utd_cpcm_probes_orca7.npz')
CONFIG = dict(MOCoefficients=False, BasisSet=True, **{'1elIntegrals': ['S']}, Densities=['all'])
PROBES = ('ch2-pbe0-tda-opt', 'ch2-pbe0-rpa-eq', 'ch2-uhf-rpa-opt', 'nh2-pbe0-rpa-opt')


@contextmanager
def point_potential():
    """CPU diagnostic for one isolated process. Keep the Gaussian surface.

    Apply the point-potential limit of benchmarks.solvent_corr.Cavity
    to the solute integrals only. The unmodified Gaussian widths are
    needed for K, the switching functions and their nuclear derivatives.
    Both modules use gto.fakemol_for_charges for the potential integrals.
    Omitting expnt selects PySCF's point-charge limit. Restore both module
    bindings after the comparison. Do not use in concurrent calculations.
    """
    from pyscf import gto
    from pyscf.solvent import pcm
    from electrolites import _tda_cpcm
    point = SimpleNamespace(**vars(gto))
    point.fakemol_for_charges = lambda coords, expnt=None: gto.fakemol_for_charges(coords)
    with patch.object(pcm, 'gto', point), patch.object(_tda_cpcm, 'gto', point):
        yield


def inputs():
    """Extend the G15 vacuum controls with matched static and optical solvents."""
    with np.load(VACUUM) as data:
        base = json.loads(str(data["cases"]))
    for case, reference in base.items():
        _, method, _ = case.split('-')
        regimes = ('eq', 'opt') if method in ('uhf', 'pbe0') else {
            'nh2-fc-rpa': ('opt',), 'ch2-fc-tda': ('eq',),
            'nh2-pbe-rpa': ('opt',), 'nh2-cam-tda': ('eq',),
        }.get(case, ())
        for regime in regimes:
            deck = reference['input'].replace(' KeepDens\n',
                ' KeepDens CPCM(Water)\n%cpcm\n num_leb 110\nend\n')
            deck = deck.replace('%tddft\n', f'%tddft\n LRCPCM 1\n CPCMEq {regime == "eq"}\n')
            yield f'{case}-{regime}', deck


def _shift(deck, key, delta):
    from pyscf.lib import param
    if key == 'field':
        if '%scf\n' not in deck:
            deck = deck.replace('%tddft\n', '%scf\nend\n%tddft\n')
        return deck.replace('%scf\n', f'%scf\n EField 0.,0.,{delta:.10f}\n')
    lines = deck.splitlines()
    atom = lines[-4].split()
    atom[-1] = f'{float(atom[-1])+delta*param.BOHR:.14f}'
    lines[-4] = ' '.join(atom)
    return '\n'.join(lines)+'\n'


def probe_inputs():
    decks = dict(inputs())
    for name in PROBES:
        for key, h in (('field', 2.e-5), ('geometry', 1.e-4)):
            for k, delta in enumerate((h, -h, h/2, -h/2)):
                yield f'{name}-{key}-{k}', _shift(decks[name], key, delta)
        for n in (302, 590):
            yield f'{name}-leb-{n}', decks[name].replace('num_leb 110', f'num_leb {n}')


def write(path, probes=False):
    path.mkdir(parents=True)
    for name, deck in (probe_inputs() if probes else inputs()):
        folder = path/name
        folder.mkdir()
        (folder/'calc.inp').write_text(deck)
        (folder/'calc.json.conf').write_text(json.dumps(CONFIG)+'\n')


def read(path, name, deck):
    """Check the selected root against the energy, .engrad and both density labels."""
    from .eom_population import _check_printed, _read_pair
    from .triplet_grad import dipole
    from .utd_population import molecule
    mol = molecule(deck)
    text = (path/'calc.out').read_text()
    _, _, mode, regime = name.split('-')
    response = 'equilibrium' if regime == 'eq' else 'non-equilibrium'
    markers = ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY', 'SCF CONVERGED AFTER',
               'CONVERGENCE OF RESIDUAL NORM', f'LR-CPCM ({response})')
    if (path/'calc.inp').read_text() != deck or not all(key in text for key in markers):
        raise ValueError(f'{path}: unexpected deck, solvent or termination')
    e0, excitation, state = re.search(
        r'E\(SCF\)\s*=\s*(\S+)\s+Eh\s+DE\(CIS\)\s*=\s*(\S+)\s+Eh \(Root\s+(\d+)\)',
        text).groups()
    e0, excitation, state = float(e0), float(excitation), int(state)
    roots = re.findall(r'^STATE\s+(\d+):\s+E=\s+([\d.]+) au.*Mult (\d+)\s*\n'
                       r'((?:[ \t]*\d+[ab] ->[ \t]*\d+[ab]\s*:\s*[\d.]+.*\n)+)', text, re.M)
    if (state != int(re.search(r' IRoot (\d+)', deck)[1]) or len(roots) != 4
            or abs(float(roots[state-1][1])-excitation) > 6.e-7):
        raise ValueError(f'{path}: unexpected roots')
    gap = min(abs(float(e)-excitation) for k, e, _, _ in roots if int(k) != state)
    pairs = re.findall(r'(\d+[ab]) ->\s*(\d+[ab])\s*:\s*([\d.]+)', roots[state-1][-1])
    i, a, weight = max(pairs, key=lambda item: float(item[2]))
    grad_file = (path/'calc.engrad').read_text()
    numbers = [float(s) for s in grad_file.splitlines() if not s.startswith('#') and len(s.split()) == 1]
    coords = np.array([s.split()[1:] for s in grad_file.strip().splitlines()[-mol.natm:]], dtype=float)
    if (len(numbers) != 2+3*mol.natm or numbers[0] != mol.natm or 'gradient in Eh/bohr' not in grad_file
            or abs(numbers[1]-e0-excitation) > 1.1e-9
            or abs(coords-mol.atom_coords()).max() > 1.e-7):
        raise ValueError(f'{path}: inconsistent nuclear gradient')
    kind = 'CIS/TDA' if mode == 'tda' else 'RPA/TD-DFT'
    blocks = text.split(kind+' DENSITY POPULATION ANALYSIS')
    if len(blocks) != 3 or not blocks[0].rstrip().endswith('UNRELAXED') or not blocks[1].rstrip().endswith('RELAXED'):
        raise ValueError(f'{path}: unexpected density analysis')
    matrices = {}
    # ORCA 7 labels the unrelaxed matrix from zero and the relaxed one from one.
    for block, tag, index in ((blocks[1], 'ur', state-1), (blocks[2], 're', state)):
        label = 'cis{}'+tag+'.singlet.iroot'+str(index)
        if (not block.lstrip().startswith(f'IROOT {state}')
                or not all('calc.'+label.format(k) in block for k in 'pr')):
            raise ValueError(f'{path}: wrong density label')
        overlap, pair = _read_pair(path, mol, 'UHF', label)
        _check_printed(mol, block, overlap, pair, 'UHF')
        matrices[tag] = pair
    moment = text.split('Level              : Relaxed density\n')[1]
    mu = np.fromstring(re.search(r'Total Dipole Moment\s*:\s*([^\n]+)', moment)[1], sep=' ')
    if (mu.shape != (3,) or int(re.search(r'State\s*:\s*(\d+)', moment)[1]) != state
            or int(re.search(r'Multiplicity\s*:\s*(\d+)', moment)[1]) != mol.spin+1
            or abs(dipole(mol, matrices['re'].sum(axis=0))-mu).max() > 1.e-8):
        raise ValueError(f'{path}: inconsistent relaxed dipole')
    points = int(re.search(r'Cavity surface points\s*\.\.\.\s+(\d+)', text)[1])
    row = dict(input=deck, state=state, gap=gap, pair=[i, a], weight=float(weight), points=points,
               scf=e0, excitation=excitation, energy=numbers[1], dipole=mu.tolist(), gradient=numbers[2:])
    return row, matrices, overlap


def collect(path):
    arrays, cases = {}, {}
    for name, deck in inputs():
        row, pair, overlap = read(path/name, name, deck)
        cases[name] = row
        arrays[name], arrays[name+'_ur'] = pair['re'], pair['ur']
        arrays[name.split('-')[0]+'_overlap'] = overlap
        if name in PROBES:
            surface = (path/name/'calc.cpcm').read_text().splitlines()
            start = next(i+1 for i, s in enumerate(surface) if 'G_width' in s)
            raw = np.array([s.split() for s in surface[start:start+row['points']]], dtype=float)
            if raw.shape != (row['points'], 10) or not np.isfinite(raw).all():
                raise ValueError(f'{name}: unexpected surface format')
            # xyz, potential, unscaled charge, switching function, Gaussian width
            arrays[name+'_surface'] = raw[:, [0, 1, 2, 4, 5, 7, 8]]
    arrays['cases'] = json.dumps(cases, sort_keys=True)
    return arrays


def collect_probes(path):
    """ORCA field and geometry derivatives and the two larger cavities."""
    with np.load(ARCHIVE) as data:
        ref = json.loads(str(data['cases']))
    arrays, cases, shifts = {}, {}, {}
    for folder, deck in probe_inputs():
        name, key, index = folder.rsplit('-', 2)
        row, pair, overlap = read(path/folder, name, deck)
        center = ref[name]
        if row['pair'] != center['pair'] or row['state'] != center['state']:
            raise ValueError(f'{folder}: inconsistent state')
        if key == 'leb':
            cases[folder] = row
            arrays[folder], arrays[folder+'_ur'] = pair['re'], pair['ur']
            arrays[name.split('-')[0]+'_overlap'] = overlap
        else:
            if (abs(row['weight']-center['weight']) > .02 or
                    abs(row['excitation']-center['excitation']) > .25*center['gap']):
                raise ValueError(f'{folder}: excessive change in energy or leading pair weight')
            group = shifts.setdefault(name+'-'+key, [])
            if len(group) != int(index):
                raise ValueError(f'{folder}: unexpected probe order')
            group.append({k: row[k] for k in ('energy', 'excitation', 'weight', 'gap')})
    checks = {}
    for label, entries in shifts.items():
        name, key = label.rsplit('-', 1)
        h = 2.e-5 if key == 'field' else 1.e-4
        target = -ref[name]['dipole'][2] if key == 'field' else ref[name]['gradient'][2]
        a, b, c, d = (entry['energy'] for entry in entries)
        slopes = [(a-b)/(2*h), (c-d)/h]
        estimate = (4*slopes[1]-slopes[0])/3
        checks[label] = dict(target=target, step=h, slopes=slopes, estimate=estimate,
                             error=target-estimate, probes=entries)
    arrays['checks'] = json.dumps(checks, sort_keys=True)
    arrays['cases'] = json.dumps(cases, sort_keys=True)
    return arrays


def surface_errors(mf, raw):
    """Compare the unscaled ORCA C-PCM file at matched surface points."""
    from scipy.spatial import cKDTree
    pcm = mf.with_solvent
    surface = pcm.surface
    distance, index = cKDTree(surface['grid_coords']).query(raw[:, :3])
    if len(set(index)) != len(index) or distance.max() > 1.e-7:
        raise ValueError('unmatched surface points')
    dm = mf.make_rdm1().sum(axis=0)
    v = pcm.v_grids_n-pcm._get_v(dm[None])[0]
    q = np.linalg.solve(pcm._intermediates['K'], -v)
    return dict(coords=float(distance.max()), potential=float(abs(v[index]-raw[:, 3]).max()),
                charge=float(abs(q[index]-raw[:, 4]).max()),
                switch=float(abs(surface['switch_fun'][index]-raw[:, 5]).max()),
                width=float(abs(surface['charge_exp'][index]-raw[:, 6]).max()))


def dominant(td, state):
    """Largest signed metric weight in the original canonical orbital order."""
    from electrolites._population import host
    occupation = host(td._scf.mo_occ)
    keep = np.ones_like(occupation, bool) if td.frozen is None else host(td.get_frozen_mask())
    pairs = []
    for spin, o, mask, x, y in zip('ab', occupation, keep, *td.xy[state-1]):
        weight = host(x)**2-host(y)**2
        if weight.size:
            i, a = np.unravel_index(weight.argmax(), weight.shape)
            occ, vir = np.where((o > 0) & mask)[0][i], np.where((o == 0) & mask)[0][a]
            pairs.append((float(weight[i, a]), [f'{occ}{spin}', f'{vir}{spin}']))
    return max(pairs)


def compare(data, name, *, level=3, gpu=False):
    from electrolites import excited_population, stockholder, utd_cpcm
    from electrolites._population import host
    from .eom_population import _partition
    from .triplet_grad import dipole
    from .utd_cpcm import PARTITIONS, molecule, solve
    ref = json.loads(str(data['cases']))[name]
    system, method, mode, regime, *surface = name.split('-')
    order = {'302': 29, '590': 41}[surface[-1]] if surface else 17
    mol, state = molecule(system, 'def2-svp'), ref['state']
    td = solve(mol, method, tda=mode == 'tda', level=level, order=order,
               equilibrium=regime == 'eq', gpu=gpu)
    result = utd_cpcm.analyze(td, state)
    delta = result['excitation']-ref['excitation']
    weight, orbitals = dominant(td, state)
    if orbitals != ref['pair'] or abs(delta) > .5*ref['gap']:
        raise ValueError(f'{name}: inconsistent excitation or orbital pair {orbitals} vs {ref["pair"]}')
    mu = dipole(mol, result['density'].sum(axis=0))
    errors = dict(excitation=abs(delta), energy=abs(result['energy']-ref['energy']),
                  scf=abs(float(td._scf.e_tot)-ref['scf']), dipole=float(abs(mu-ref['dipole']).max()),
                  gradient=float(abs(result['gradient'].ravel()-ref['gradient']).max()))
    overlap = data[system+'_overlap']
    grid = surface_errors(td._scf, data[name+'_surface']) if not gpu and name in PROBES else {}
    for relaxed, key, tag in ((False, name+'_ur', 'fixed'), (True, name, 'relaxed')):
        p = excited_population.analyze(td, state, methods=PARTITIONS, relaxed=relaxed)
        pair = data[key]
        if relaxed:
            errors['density'] = float(abs(host(result['density'])-pair).max())
        for method in PARTITIONS:
            if method == 'hirshfeld':
                h = stockholder.hirshfeld(td._scf, dm=pair, level=3, moments=False)
                values = h['charges'], h['spin']
            else:
                values = _partition(mol, overlap, pair, method)
            for k, value in zip(('charges', 'spin'), values):
                errors[f'{tag}_{method}_{k}'] = float(abs(p[method][k]-value).max())
    return dict(case=name, backend=result['backend'], level=level, points=result['cpcm']['points'],
                root_residual=result['root_residual'], orbital_residual=result['orbital_residual'],
                pair=orbitals, weight=weight, orca_weight=ref['weight'], orca_gap=ref['gap'],
                orca_points=ref['points'], gradient_z=float(result['gradient'][0, 2]), mu_z=float(mu[2]),
                surface_errors=grid, errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write', type=Path)
    group.add_argument('--write-probes', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--collect-probes', type=Path)
    group.add_argument('--compare', action='store_true')
    group.add_argument('--compare-probes', action='store_true')
    group.add_argument('--water', action='store_true')
    parser.add_argument('--point', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.write_probes:
        write(args.write_probes, probes=True)
    elif args.collect:
        arrays = collect(args.collect)
        with (args.collect/ARCHIVE.name).open('xb') as file:
            np.savez_compressed(file, **arrays)
    elif args.collect_probes:
        arrays = collect_probes(args.collect_probes)
        with (args.collect_probes/PROBE_ARCHIVE.name).open('xb') as file:
            np.savez_compressed(file, **arrays)
    elif args.point and args.gpu:
        parser.error('point-potential diagnostic requires CPU')
    else:
        with point_potential() if args.point else nullcontext():
            if args.water:
                from . import td_cpcm_orca
                cases = json.loads(td_cpcm_orca.ARCHIVE.read_text())['cases']
                for name in args.cases or cases:
                    row = td_cpcm_orca.compare(name, cases[name], gpu=args.gpu)
                    print(json.dumps(dict(row, point=args.point), allow_nan=False), flush=True)
            else:
                with np.load(PROBE_ARCHIVE if args.compare_probes else ARCHIVE) as data:
                    for name in args.cases or json.loads(str(data['cases'])):
                        row = compare(data, name, level=args.level, gpu=args.gpu)
                        print(json.dumps(dict(row, point=args.point), allow_nan=False), flush=True)
