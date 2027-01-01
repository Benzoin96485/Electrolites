"""Reproduce POLY_ANISO rank-one tables and SOC basis controls.

See docs/M3_POLY_ANISO_EXCHANGE.md. The phase and rotation controls change
both the eigenvectors and the operators, leaving the local physics fixed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import numbers
from benchmarks.aniso_local import DATA as LOCAL, FIELDS, _half
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso, aniso_exchange as ex

DATA = LOCAL.with_name('aniso_exchange_orca7.json')
BASE = ('af', 'f', 'lin3', 'dip', 'mixed', 'flip', 'eight', 'analytic', 'axial')
CHANGES = dict(phase_left=('af', 0, 'phase'), phase_right=('af', 1, 'phase'),
               rotate_left=('af', 0, 'rotate'), rotate_right=('af', 1, 'rotate'),
               rotate_dip=('dip', 1, 'rotate'), rotate_mixed=('mixed', 0, 'rotate'),
               phase_eight=('eight', 0, 'phase'), rotate_eight=('eight', 0, 'rotate'))


def cases():
    saved = json.loads(LOCAL.read_text())
    result = {}
    for name in BASE:
        item = saved['cases']['p_'+name]
        result[name] = dict(input=item['input'], files=item['files'])
    for name, (original, site, change) in CHANGES.items():
        result[name] = dict(**result[original], site=site, change=change)
    s = result['af']['input'].replace(' 2 2\nPAIR', ' 4 4\nPAIR')
    result['quartets'] = dict(input=s, files=[0, 1])
    return saved['sha256'], result


def change_basis(n, change):
    u = np.eye(n, dtype=complex)
    if change == 'phase':
        u[0, 0] = 1j
    elif change == 'rotate':
        u[:2, :2] = [[.6, -.8], [.8, .6]]
    else:
        raise ValueError('unknown change of basis')
    return u


def transformed(file, change):
    """Change the lowest SOC doublet in a copy of a 40-state cobalt file."""
    lines = file.read_text().splitlines()
    if len(set(lines[lines.index('$eso')+2].split()[:2])) != 1:
        raise ValueError('the first two levels must coincide')
    u = change_basis(40, change)
    keys = [f'{key}_{axis}' for key in ('spin', 'magn', 'edipm') for axis in 'xyz']
    for key in keys + ['eigen']:
        start = [lines.index('$'+key+p)+2 for p in 'ri']
        if not all(lines[k-1].split() == ['40', '40'] for k in start):
            raise ValueError('expected the reference 40-state files')
        a, b = (np.loadtxt(lines[k:k+320]).reshape(40, 40) for k in start)
        v = (a+1j*b) @ u
        if key != 'eigen':
            v = u.conj().T @ v
        for k, data in zip(start, (v.real, v.imag)):
            lines[k:k+320] = [' '.join(f'{x:22.14E}' for x in row) for row in data.reshape(-1, 5)]
    return '\n'.join(lines)+'\n'


def prepare(root, sources):
    hashes, inputs = cases()
    files = [sources/f'{stem}.CASSCF.anisofile' for stem in ('co', 'cobalt')]
    if [hashlib.sha256(f.read_bytes()).hexdigest() for f in files] != hashes:
        raise ValueError('expected the reference electronic inputs')
    for name, row in inputs.items():
        d = root/'native'/name
        d.mkdir(parents=True)
        (d/'poly.in').write_text(row['input'])
        for site, key in enumerate(row['files']):
            target = d/f'aniso_{site+1}.input'
            if site == row.get('site'):
                target.write_text(transformed(files[key], row['change']))
            else:
                target.write_bytes(files[key].read_bytes())


def _read_terms(text, expected):
    parts = ('Full Interaction', 'Isotropic Term', 'Symmetric Term', 'Anti-Symmetric Term')
    terms = {}
    lines = text.split('FIRST-ORDER ANISOTROPIC MAGNETIC COUPLING')[1].split('%%%')[0].splitlines()
    if 'coordinate system of main magnetic axes' not in '\n'.join(lines):
        raise ValueError('unexpected native basis label')
    for k, line in enumerate(lines):
        cells = [v.strip() for v in line.split('|')]
        if len(cells) < 5 or cells[1] not in expected:
            continue
        row = terms.setdefault(cells[1], dict(matrices=[], weights=[]))
        if cells[2] != parts[len(row['weights'])]:
            raise ValueError('unexpected decomposition order')
        row['matrices'].append([numbers(r.split('|')[-2]) for r in lines[k-1:k+2]])
        row['weights'].append(float(cells[3]))
    if set(terms) != set(expected):
        raise ValueError('missing native interaction')
    for row in terms.values():
        if np.shape(row['matrices']) != (4, 3, 3) or row['weights'][0] != 100.:
            raise ValueError('incomplete native table')
    return terms


def collect(root):
    hashes, inputs = cases()
    originals = [root/'native/af'/f'aniso_{k}.input' for k in (1, 2)]
    if [hashlib.sha256(f.read_bytes()).hexdigest() for f in originals] != hashes:
        raise ValueError('unrecognized cobalt files')
    for name, row in inputs.items():
        d = root/'native'/name
        text = (d/'poly.out').read_text()
        row['status'] = int((d/'poly.status').read_text())
        if row['status'] or 'POLY_ANISO ENDED  OK' not in text or row['input'] != (d/'poly.in').read_text():
            raise ValueError('unexpected run or input')
        for site, key in enumerate(row['files']):
            f = originals[key]
            reference = transformed(f, row['change']) if site == row.get('site') else f.read_text()
            if (d/f'aniso_{site+1}.input').read_text() != reference:
                raise ValueError('mismatched basis change')
        header = [numbers(x) for x in text.splitlines() if re.search(r'g[XYZ] = +\S+ [XYZ]m :', x)]
        row['g_axes'] = np.array(header).reshape(2, 3, 4).tolist()
        expected = ['LINES-3' if 'LIN3' in row['input'] else 'LINES-1']
        if 'COOR' in row['input']:
            expected.append('DIPOLE-DIPOLE')
        row['terms'] = _read_terms(text, expected)
        e = text.split('EigenValues of the Magnetic Interaction')[1].split('EigenVectors')[0]
        row['energy'] = [numbers(x)[-2] for x in e.splitlines() if re.match(r'^\s+\d+\s+\|', x)]
        n = int(np.prod(_dims(row['input'])))
        if len(row['energy']) != n or f'included  {n} exchange states' not in text:
            raise ValueError('incomplete exchange manifold')
        row['zeeman'] = []
        for i, direction in enumerate(([0., 0., 1.], [1., -2., 3.]), 1):
            f = d/f'zeeman_energy_{i:03d}.dat'
            axis = np.array(f.read_text().splitlines()[0].split(':')[1].split(), float)
            np.testing.assert_allclose(axis, direction/np.linalg.norm(direction), atol=1.e-12)
            scan = np.loadtxt(f)
            np.testing.assert_allclose(scan[:, 0], FIELDS)
            if scan.shape != (len(FIELDS), n+1):
                raise ValueError('incomplete Zeeman table')
            row['zeeman'].append(scan[:, 1:].tolist())
    return dict(sha256=hashes, cases=inputs)


def _dims(text):
    return [int(x) for x in text.split('NNEQ\n')[1].splitlines()[2].split()]


def setup(row, models):
    text = row['input']
    local = [models[i] for i in row['files']]
    if ' B B' in text:
        local.append(_half(numbers(text.split(' B B\n')[1].splitlines()[0])[:3]))
    if len(local) == 1:
        local.append(_half(2.3))
    if 'site' in row:
        i = row['site']
        m = local[i]
        u = change_basis(len(m.energies_cm), row['change'])
        local[i] = aniso.SpinOrbitModel(m.energies_cm, u.conj().T @ m.spin @ u, u.conj().T @ m.orbital @ u)
    position = [None, None]
    if 'COOR' in text:
        position = np.array([numbers(x) for x in text.split('COOR\n')[1].splitlines()[:2]])/aniso.nist.BOHR
    centers = [aniso.Center(m, n, p) for m, n, p in zip(local, _dims(text), position, strict=True)]
    j = numbers(re.search(r'^(?:PAIR|LIN3)\s+1\s+(.+)', text, re.M)[1])
    return centers, j[0] if len(j) == 1 else j, 'COOR' in text


def compare(saved):
    archive, co = replay()
    if archive['sha256'] != saved['sha256']:
        raise ValueError('different electronic files')
    models = [model(co), model(archive['cobalt'])]
    for name, row in saved['cases'].items():
        sites, j, dip = setup(row, models)
        raw = ex.project(*sites, j, dipolar=dip, basis='input')
        mag = ex.project(*sites, j, dipolar=dip)
        results = {}
        for key, data in row['terms'].items():
            item = raw.dipolar if key == 'DIPOLE-DIPOLE' else raw.exchange
            tables = [item.matrix_cm, np.eye(3)*item.isotropic_cm, item.symmetric_cm, item.antisymmetric_cm]
            results['dip' if key == 'DIPOLE-DIPOLE' else 'exchange'] = abs(np.array(tables)-data['matrices']).max()
            error = abs(item.weights_percent-data['weights'][1:]).max()
            results['weight'] = max(results.get('weight', 0.), error)
        # Compare the complete interaction, with on-site energies restored.
        h = raw.operator_cm()
        a, b = (c.model.energies_cm[:c.nstates] for c in sites)
        e = np.linalg.eigvalsh(h + np.diag(np.add.outer(a, b).ravel()))
        results['levels'] = abs(e-row['energy']).max()
        results['iso_input'] = raw.exchange.isotropic_cm
        results['iso_mag'] = mag.exchange.isotropic_cm
        results['fraction_input'] = raw.bilinear_fraction
        results['fraction_mag'] = mag.bilinear_fraction
        if name in CHANGES:
            other = saved['cases'][CHANGES[name][0]]
            results['axis_change'] = abs(np.array(row['g_axes'])-other['g_axes']).max()
            results['level_change'] = abs(np.array(row['energy'])-other['energy']).max()
            results['zeeman_change'] = abs(np.array(row['zeeman'])-other['zeeman']).max()
        yield name, results


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--prepare', type=Path)
    source.add_argument('--collect', type=Path)
    ap.add_argument('--sources', type=Path, default=Path('.'))
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare, args.sources)
    else:
        if args.collect:
            DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'), allow_nan=False)+'\n')
        for key, result in compare(json.loads(DATA.read_text())):
            print(key, ' '.join(f'{k}={v:.9g}' for k, v in result.items()))
