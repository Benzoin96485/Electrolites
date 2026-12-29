"""ORCA 7.0.0 full TDHF/TDDFT LR-CPCM checks from energies and gradients.

    python -m benchmarks.triplet_cpcm_orca --write DIR
    # Run ORCA in every directory, then orca_2json calc.gbw
    # for every displacement under hf-t2-eq, hf-t2-vac, h2s-t2-vac and pbe0-t2-eq.
    python -m benchmarks.triplet_cpcm_orca --collect DIR
    python -m benchmarks.triplet_cpcm_orca
"""
import argparse
import json
from pathlib import Path
import re

from .tda_cpcm_orca import DATA
from .tda_hessian_orca import _probe_input


ARCHIVE = Path(__file__).with_name('data')/'triplet_cpcm_orca7.json'
STEPS = (0., -.002, -.001, .001, .002)
CASES = ('hf-t1', 'hf-t2', 'pbe-t1', 'pbe0-t1', 'hf-s1', 'pbe0-s1')
CONTROLS = ('hf-t3-eq', 'hf-s2-eq', 'pbe0-t2-eq', 'hf-t1-vac', 'hf-t2-vac', 'hf-t3-vac',
            'hf-t2-tda', 'hf-t2-vactda', 'hf-t2-roots2', 'hf-t2-roots6',
            'hf-t4-eq', 'hf-t4-vac', 'hf-t4-tda', 'h2s-t2-vac', 'h2s-t4-vac', 'h2s-t4-vactda',
            'hf-t4-roots6', 'hf-t4-vacroots6', 'h2s-t4-vacroots6', 'pbe0-t4-eq', 'pbe0-t4-tda')
VECTORS = ('hf-t1-eq', 'hf-t2-eq', 'hf-t3-eq', 'hf-s1-eq', 'hf-t2-vac', 'hf-t3-vac',
           'hf-t4-eq', 'hf-t4-vac', 'h2s-t2-vac', 'h2s-t4-vac')
H2S = 'S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8'


def inputs():
    """Use the fixed angular rule, tight SCF and full orbital space of G01."""
    regular = [case+'-'+r for case in CASES for r in ('eq', 'opt')]
    for name in regular+list(CONTROLS):
        method, state, mode = name.split('-')
        ref = f'hf-{state[0]}1-{mode != "opt"}'
        deck = DATA['cases']['fixed'][ref]['input']
        if method == 'h2s':
            deck = deck.split('* xyz 0 1\n')[0]+'* xyz 0 1\n'+H2S.replace('; ', '\n')+'\n*\n'
        else:
            deck = deck.replace('! HF ', f'! {method.upper()} ')
        deck = deck.replace(' IRoot 1\n', f' IRoot {state[1]}\n')
        if not mode.endswith('tda'):
            deck = deck.replace('TDA true', 'TDA false')
        if mode.startswith('vac'):
            deck = deck.replace(' CPCM(Water)', '').replace('%cpcm\n num_leb 110\nend\n', '')
            deck = deck.replace(' LRCPCM 1\n CPCMEq True\n', '')
        if 'roots' in mode:
            deck = deck.replace(' NRoots 4', ' NRoots '+mode[-1])
        for i, step in enumerate(STEPS):
            yield name, i, _probe_input(dict(input=deck, axis=1), step)
        if name in VECTORS:
            for j in range(9):
                if j != 1:
                    for step in STEPS[1:]:
                        i += 1
                        yield name, i, _probe_input(dict(input=deck, axis=j), step)


def _properties(path, mult, root, mode, ground, values):
    """Cross-check state identity without assuming a global excitation index."""
    text = (path/'calc.property.txt').read_text()

    def scalar(section, key):
        return re.search('&'+key+r' \[.*?\]\s+(\S+)', section)[1].strip('"')

    def array(section, key):
        block = section.split('&'+key+' [')[1].split('&Dim (')[1]
        n = int(block.split(',')[0])
        return [float(x.split()[1]) for x in block.splitlines()[3:3+n]]

    states = text.split('$CIS_Energies\n')[1].split('$End')[0]
    labels = list(zip(array(states, 'Mult'), array(states, 'Root')))
    # Property energy indices are zero-based within each multiplicity.
    index = labels.index((mult, root-1))
    energies = array(states, 'totalEnergy')
    energy = energies[index]
    grad = text.split('$CIS_Nuc_Gradient\n')[1].split('$End')[0]
    moment = 'CIS' if mode in ('CIS', 'TDA') else 'RPA'
    dip = text.split('$'+moment+'_Dipole_Moment\n')[1].split('$End')[0]
    if (labels.count((mult, root-1)) != 1 or scalar(states, 'mode') != mode
            or abs(float(scalar(states, 'e0'))-ground) > 1.e-11
            or abs(float(scalar(text, 'FinalEnergy'))-energy) > 1.e-11
            or abs(values[1]-energy) > 1.e-11
            or int(scalar(grad, 'State')) != root
            or int(scalar(dip, 'State')) != root or int(scalar(dip, 'Mult')) != mult
            or max(abs(a-b) for a, b in zip(array(grad, 'grad'), values[2:], strict=True)) > 1.e-11):
        raise ValueError(f'{path}: inconsistent energy, gradient or state in property file')
    return energy, [energies[labels.index((mult, i))]-ground
                    for i in range(sum(m == mult for m, _ in labels))]


def read(path, name, deck):
    if (path/'calc.inp').read_text() != deck:
        raise ValueError(f'{path}: unexpected ORCA input')
    text = (path/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'{path}: expected a normal ORCA 7.0.0 termination')
    method, state, regime = name.split('-')
    flag = 'non-equilibrium' if regime == 'opt' else 'equilibrium'
    vacuum = regime.startswith('vac')
    if not vacuum and f'LR-CPCM ({flag})' not in text:
        raise ValueError(f'{path}: unexpected dielectric mode')
    mult = 3 if state[0] == 't' else 1
    pattern = (r'^STATE\s+\d+:\s+E=\s+([\d.]+) au.*Mult '+str(mult)
               + r'\s*\n((?:[ \t]*\d+a ->[ \t]*\d+a[ \t]*:[ \t]*[\d.]+.*\n)+)')
    roots = re.findall(pattern, text, re.M)
    if len(roots) != int(re.search(r' NRoots (\d+)', deck)[1]):
        raise ValueError(f'{path}: incomplete roots in the selected sector')
    n = int(state[1])-1
    target = ('TRIPLET ' if mult == 3 else '')+f'IROOT {n+1}'
    spin, label, flag = ('triplet', 'Triplet root', 'YES') if mult == 3 else ('singlet', 'Root', 'NO')
    de = re.search(r'DE\(CIS\)\s*=\s*([\d.]+) Eh \('+label+r'\s+(\d+)\)', text)
    if (not re.search(r'^\s*'+target+r'\s*$', text, re.M)
            or not re.search(r'Triplet state\s+\.\.\. '+flag, text)
            or f'calc.cispre.{spin}.iroot{n+1}' not in text or not de or int(de[2]) != n+1):
        raise ValueError(f'{path}: selected gradient root does not match the input')
    e, lines = roots[n]
    gap = min(abs(float(other[0])-float(e)) for i, other in enumerate(roots) if i != n)
    labels = re.findall(r'(\d+a) ->\s*(\d+a)\s*:\s*([\d.]+)', lines)
    occ, vir, weight = max(labels, key=lambda item: float(item[2]))
    engrad = (path/'calc.engrad').read_text()
    values = [float(v) for v in engrad.splitlines() if not v.startswith('#') and len(v.split()) == 1]
    ground = float(re.search(r'^Total Energy\s*:\s*([-\d.]+) Eh', text, re.M)[1])
    coords = deck.split('* xyz 0 1\n')[1].splitlines()[:3]
    expected = [float(x)/.529177210903 for atom in coords for x in atom.split()[1:]]
    recorded = [float(x) for atom in engrad.strip().splitlines()[-3:] for x in atom.split()[1:]]
    if ('gradient in Eh/bohr' not in engrad or 'coordinates in Bohr' not in engrad
            or max(abs(a-b) for a, b in zip(expected, recorded, strict=True)) > 1.e-7
            or len(values) != 11 or values[0] != 3 or abs(values[1]-ground-float(e)) > 6.e-7
            or abs(values[1]-ground-float(de[1])) > 6.e-10):
        raise ValueError(f'{path}: gradient file does not match the selected state')
    hf = method in ('hf', 'h2s')
    if regime.endswith('tda'):
        mode = 'CIS' if hf else 'TDA'
    else:
        mode = 'RPA' if hf else 'TD-DFT'
    energy, sector = _properties(path, mult, n+1, mode, ground, values)
    points = 0 if vacuum else int(re.search(r'Cavity surface points\s*\.\.\.\s+(\d+)', text)[1])
    return dict(energy=values[1], gradient=values[2:], gap=gap, points=points, weight=float(weight),
                pair=[occ, vir], excitation=energy-ground, printed=float(de[1]), ground=ground,
                sector=sector)


def _triplet_vectors(path, row):
    """Read the four triplets of these particular ORCA 7.0.0 full TD decks.

    The default JSON export need not contain the requested triplet. Use it
    for orbitals only and identify the triplet X±Y pairs in the CIS file by
    spin, energy, metric and the dominant contribution in the text output.
    """
    import numpy as np
    from .cas_xray import molecule, orbitals

    mol = molecule((path/'calc.inp').read_text(), 'def2-svp')
    data = json.loads((path/'calc.json').read_text())
    c = orbitals(mol, data)
    raw = (path/'calc.cis').read_bytes()
    no = mol.nelectron//2
    record = np.dtype([('label', '<6i4'), ('e', '<2f8'), ('a', '<f8', (no, mol.nao-no))])
    if (len(raw) != 36+16*record.itemsize
            or list(np.frombuffer(raw, '<i4', 9)) != [16, 0, no-1, no, mol.nao-1, -1, -1, -1, -1]):
        raise ValueError(f'{path}: unsupported CIS file layout')
    pairs = np.frombuffer(raw, record, offset=36)[8:]
    p, m = pairs['a'][::2], pairs['a'][1::2]
    weights = (p*m)[1]
    i, a = np.unravel_index(np.argmax(weights), weights.shape)
    if (not np.all(pairs['label'][:, 2] == 3)
            or not np.allclose(pairs['e'][:, 0], np.repeat(row['sector'], 2), rtol=0., atol=1.e-10)
            or not np.allclose(np.sum(p*m, axis=(1, 2)), 1., rtol=0., atol=1.e-8)
            or row['pair'] != [f'{i}a', f'{a+no}a'] or abs(row['weight']-weights.max()) > 1.e-5):
        raise ValueError(f'{path}: triplet vectors do not match the printed roots')
    pnorm = np.linalg.norm(p, axis=(1, 2), keepdims=True)
    t = c[:, :no] @ (p/pnorm) @ c[:, no:].T
    ynorm = np.linalg.norm(p-m, axis=(1, 2))/(2*np.sqrt(2.))
    return mol, t, ynorm, (c, p, m)


def _metric_coefficient(mol, c, p, m):
    """Coefficient of omega in the explicit energy-weighted overlap term.

    The CIS file uses P:M = 1. In the restricted PySCF convention both
    vectors are divided by sqrt(2). Only the symmetric AO part contributes.
    """
    import numpy as np

    no = mol.nelectron//2
    o, v = c[:, :no], c[:, no:]
    w = o @ (p @ m.swapaxes(1, 2)) @ o.T + v @ (p.swapaxes(1, 2) @ m) @ v.T
    w = .5*(w+w.swapaxes(1, 2))
    ds = -mol.intor('int1e_ipovlp')
    return np.concatenate([-2*np.einsum('xij,rij->rx', ds[:, i:j], w[:, i:j])
                           for i, j in mol.aoslice_by_atom()[:, 2:]], axis=1)


def _track(path, rows):
    """Match all four triplets through the rectangular AO overlap matrix."""
    import numpy as np
    from pyscf import gto

    mol, t, y, uv = _triplet_vectors(path/'0', rows[0])
    scores = []
    for i, row in enumerate(rows[1:], 1):
        moved, other, _, _ = _triplet_vectors(path/str(i), row)
        s = gto.intor_cross('int1e_ovlp', mol, moved)
        scores.append(abs(np.einsum('rij,sij->rs', s.T @ t @ s, other)))
    scores = np.asarray(scores)
    if not np.all(scores.argmax(axis=2) == np.arange(4)):
        raise ValueError(f'{path}: unexpected reordering of the TDHF triplets')
    return dict(roots=rows[0]['sector'], y_norm=y.tolist(), displaced=len(scores),
                metric_coefficient=_metric_coefficient(mol, *uv).tolist(),
                min_overlap=scores.diagonal(axis1=1, axis2=2).min(axis=0).tolist(),
                max_other=(scores*(1-np.eye(4))).max(axis=(0, 2)).tolist())


def collect(path):
    records = {}
    decks = {}
    for name, i, deck in inputs():
        if not i:
            decks[name] = deck
        rows = records.setdefault(name, [])
        rows.append(read(path/name/str(i), name, deck))
    cases = {}
    for name, rows in records.items():
        center = rows[0]
        if any((r['points'], r['pair']) != (center['points'], center['pair']) for r in rows):
            raise ValueError(f'{name}: surface or dominant configuration changed')
        cases[name] = dict(input=decks[name], points=center['points'], pair=center['pair'],
                           min_gap=round(min(r['gap'] for r in rows), 6),
                           min_weight=min(r['weight'] for r in rows),
                           excitation=center['excitation'], printed=center['printed'],
                           ground=center['ground'], sector=center['sector'],
                           energies=[r['energy'] for r in rows[:5]],
                           gradient=center['gradient'])
        if name in VECTORS:
            sets = [[r['energy'] for r in rows[i:i+4]] for i in range(5, len(rows), 4)]
            sets.insert(1, cases[name]['energies'][1:])
            cases[name]['displaced'] = sets
        if name in ('hf-t2-eq', 'hf-t2-vac', 'h2s-t2-vac', 'pbe0-t2-eq'):
            cases[name]['tracking'] = _track(path/name, rows)
            # Changing only IRoot must give the same TD energy list.
            # Axis-only cases share the first five geometries.
            for k in (1, 3, 4):
                other = name.replace('t2', 't'+str(k))
                if other in records:
                    common = min(len(rows), len(records[other]))
                    if any(abs(a['sector'][k-1]-b['excitation']) > 1.e-8
                           for a, b in zip(rows[:common], records[other][:common])):
                        raise ValueError(f'{other}: excitation depends on selected IRoot')
    return dict(program='ORCA 7.0.0', units='Hartree and bohr', axis=1, steps=STEPS, cases=cases)


def probes(data):
    for name, case in data['cases'].items():
        e0, em, el, er, ep = case['energies']
        h = data['steps'][-1]
        coarse, fine = (ep-em)/(2*h), (er-el)/h
        g = case['gradient'][data['axis']]
        yield dict(case=name, energy=e0, gradient=g, coarse=coarse, fine=fine,
                   error=g-(4*fine-coarse)/3)


def vectors(data):
    """All signed derivatives, in atom-major order and Eh/bohr."""
    h = data['steps'][-1]
    for name in VECTORS:
        case = data['cases'][name]
        coarse = [(p-m)/(2*h) for m, _, _, p in case['displaced']]
        fine = [(p-m)/h for _, m, p, _ in case['displaced']]
        extrapolated = [(4*f-c)/3 for c, f in zip(coarse, fine)]
        yield dict(case=name, gradient=case['gradient'], coarse=coarse, fine=fine,
                   extrapolated=extrapolated,
                   error=[g-e for g, e in zip(case['gradient'], extrapolated)])


def predictions(data):
    """A diagnostic of the observed ORCA errors, never a gradient correction."""
    for row in vectors(data):
        name = row['case']
        system, label, regime = name.split('-')
        if not label.startswith('t') or label == 't1':
            continue
        i = int(label[1])-1
        track = data['cases'][system+'-t2-'+regime]['tracking']
        levels = track['roots']
        delta = track['metric_coefficient'][i]
        # If each X+Y / X-Y pair repeats its excitation energy, then
        # indexing by zero-based root i instead of 2*i reads level i//2.
        model = [(levels[i//2]-levels[i])*x for x in delta]
        adjacent = [(levels[i-1]-levels[i])*x for x in delta]
        error = row['error']
        yield dict(case=name, predicted=model, previous_root=adjacent,
                   max_error=max(map(abs, error)),
                   residual=max(abs(a-b) for a, b in zip(error, model)),
                   previous_residual=max(abs(a-b) for a, b in zip(error, adjacent)))


def axis_predictions(data):
    """Test the same metric coefficient on one PBE0 Cartesian component."""
    track = data['cases']['pbe0-t2-eq']['tracking']
    levels = track['roots']
    for row in probes(data):
        if row['case'] in ('pbe0-t2-eq', 'pbe0-t4-eq'):
            i = int(row['case'].split('-')[1][1])-1
            coefficient = track['metric_coefficient'][i][data['axis']]
            model = (levels[i//2]-levels[i])*coefficient
            adjacent = (levels[i-1]-levels[i])*coefficient
            yield dict(case=row['case'], predicted=model, previous_root=adjacent,
                       error=row['error'], residual=row['error']-model,
                       previous_residual=row['error']-adjacent)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path, metavar='DIR', help='write new input tree')
    mode.add_argument('--collect', type=Path, metavar='DIR', help='parse completed calculations')
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True)
        for name, i, deck in inputs():
            path = args.write/name/str(i)
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(deck)
    else:
        if args.collect:
            data = collect(args.collect)
            payload = json.dumps(data, indent=1, allow_nan=False)+'\n'
            with (args.collect/ARCHIVE.name).open('x') as f:
                f.write(payload)
        else:
            data = json.loads(ARCHIVE.read_text())
        for row in probes(data):
            print(json.dumps(row, allow_nan=False))
        for row in vectors(data):
            print(json.dumps(row, allow_nan=False))
        for row in predictions(data):
            print(json.dumps(row, allow_nan=False))
        for row in axis_predictions(data):
            print(json.dumps(row, allow_nan=False))
