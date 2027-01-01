"""Native SYMM/COOR controls and two competing transformations.

See docs/M3_POLY_ANISO_SYMMETRY.md. Run python -m benchmarks.aniso_symmetry
for offline replay. Use --prepare DIR --sources SRC for handoff to ORCA
and --collect DIR for fresh POLY_ANISO tables.
"""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import numbers
from benchmarks.aniso_zeeman import DATA as CUT, model, replay
from electrolites import aniso, aniso_exchange

DATA = CUT.with_name('aniso_symmetry_orca7.json')
CASES = (
    'b_open', 'b_zero', 'b_no_coords', 'b_translated', 'b_wide', 'b_closed',
    'three_open', 'three_zero', 'three_no_coords', 'three_full', 'three_lin3', 'three_zero_lin3',
    'three_reversed', 'triangle_ordered', 'triangle2', 'tetra_ordered', 'tetra_full_ordered',
    'tetra_invert', 'mixed', 'manual_2', 'manual_2_fixed', 'manual_2_c2',
    'mirror_doublet', 'c2_doublet', 'c2_doublet_no_coords',
    'd_c2', 'd_c3', 'd_c3_transpose', 'd_c4', 'd_c4_inv', 'd_c4_flip',
    'd_inv', 'd_mirror', 'd_opposite', 'x_inv', 'x_identity', 'x_mirror', 'x_opposite',
    'iso_identity', 'iso_inv', 'iso_mirror', 'iso_opposite', 'iso_c2', 'iso_c3', 'iso_c4',
    'd_explicit', 'iso_d_explicit', 'iso_d_inv', 'iso_d_c4', 'iso_d_c4_flip', 'iso_d_mirror', 'iso_d_opposite',
)
ERRORS = {'three_reversed': 'the index of the first site is smaller than the',
          'manual_2': '|E/D| for center  2 > 1/3'}
FIELDS = np.linspace(.25, 5.75, 4)
DIRECTIONS = np.array([[1., 0., 0.], [0., 0., 1.], [1., -2., 3.]])
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]


def parameters(row):
    """Decode only the record layouts used in this benchmark."""
    text = row['input']
    lines = text.split('NNEQ\n')[1].splitlines()
    num = int(lines[0].split()[0])
    counts, dims = [list(map(int, line.split())) for line in lines[1:3]]
    kinds = ['A']*num if lines[0].endswith('T') else lines[3].split()
    ids = iter(row['files'])
    gs = iter(lines[4:])
    sites = []
    for kind, n in zip(kinds, dims, strict=True):
        if kind == 'A':
            sites.append((n, next(ids), None))
        else:
            g = numbers(next(gs))
            if g[3:] != [0., 0.]:
                raise ValueError('expected two final zeroes')
            sites.append((n, None, g[:3]))
    if '\nSYMM\n' in text:
        rec = iter(text.split('\nSYMM\n')[1].splitlines())
        ops = []
        for i, count in enumerate(counts, 1):
            if int(next(rec)) != i:
                raise ValueError('unexpected order of site types')
            ops.append(np.array([numbers(next(rec)) for _ in range(3*count)]).reshape(count, 3, 3))
    else:
        if counts != [1]*num:
            raise ValueError('missing SYMM operations')
        ops = [[np.eye(3)] for _ in counts]
    positions = [None]*num
    if '\nCOOR\n' in text:
        coordinates = text.split('\nCOOR\n')[1].splitlines()[:num]
        positions = np.array([numbers(x) for x in coordinates])/aniso.nist.BOHR
    lines = re.split(r'\n(?:PAIR|LIN3)\n', text)[1].splitlines()
    edges = []
    for line in lines[1:1+int(lines[0])]:
        i, j, *vals = line.split()
        values = list(map(float, vals))
        edges.append((int(i)-1, int(j)-1, values[0] if len(values) == 1 else values))
    return sites, ops, positions, edges


def _matrices(text):
    result = []
    lines = text.split('FIRST-ORDER ANISOTROPIC MAGNETIC COUPLING')[1].split('%%%')[0].splitlines()
    for k, line in enumerate(lines):
        if '| Full Interaction    |' not in line:
            continue
        idx, key = line.split('|')[:2]
        _, i, j = map(int, re.findall(r'\d+', idx))
        matrix = [numbers(r.split('|')[-2]) for r in lines[k-1:k+2]]
        if np.shape(matrix) != (3, 3):
            raise ValueError('missing printed rows')
        result.append([i-1, j-1, key.strip(), matrix])
    return result


def prepare(root, sources):
    archive = json.loads(DATA.read_text())
    files = [(sources/f'{stem}.CASSCF.anisofile').read_bytes() for stem in ('co', 'cobalt')]
    if [hashlib.sha256(data).hexdigest() for data in files] != archive['sha256']:
        raise ValueError('expected the reference electronic inputs')
    for name, row in archive['cases'].items():
        d = root/'native'/name
        d.mkdir(parents=True)
        (d/'poly.in').write_text(row['input'])
        for site, key in enumerate(row['files'], 1):
            (d/f'aniso_{site}.input').write_bytes(files[key])


def collect(root):
    archive, _ = replay()
    inputs = {}
    for name in CASES:
        d = root/'native'/name
        text = (d/'poly.out').read_text()
        files = [archive['sha256'].index(hashlib.sha256(f.read_bytes()).hexdigest())
                 for f in sorted(d.glob('aniso_*.input'))]
        status = int((d/'poly.status').read_text())
        row = inputs[name] = dict(input=(d/'poly.in').read_text(), files=files, status=status)
        ok = 'POLY_ANISO ENDED  OK' in text
        if status or ok != (name not in ERRORS):
            raise ValueError(f'unexpected termination for {name}')
        if not ok:
            if ERRORS[name] not in text or 'THE CODE WILL STOP NOW' not in text:
                raise ValueError('unexpected diagnostic')
            row['error'] = ERRORS[name]
            continue
        sites, ops, positions, edges = parameters(row)
        n = sum(map(len, ops))
        dim = int(np.prod([s[0]**len(group) for s, group in zip(sites, ops, strict=True)]))
        if f'included  {dim} exchange states' not in text:
            raise ValueError('truncated native spectrum')
        lines = text.splitlines()
        axes = [numbers(x) for x in lines if re.search(r'g[XYZ] = +\S+ [XYZ]m :', x)]
        row['g_axes'] = np.array(axes[-3*n:]).reshape(n, 3, 4).tolist()
        if 'SYMM' in row['input']:
            actual = [int(x.split(':')[-1])-1 for x in lines if 'Type of this center' in x]
            np.testing.assert_array_equal(actual, np.repeat(np.arange(len(ops)), list(map(len, ops))))
        dip = positions[0] is not None
        if dip:
            row['xyz'] = [numbers(x) for x in lines if 'Coordinates of this center' in x
                          or 'Cartesian coordinates (x,y,z), in Angstrom' in x][-n:]
        rows = text.split('EigenValues of the Magnetic Interaction')[1].split('EigenVectors')[0]
        en = np.array([numbers(x) for x in rows.splitlines() if re.match(r'^\s+\d+\s+\|', x)])
        if en.shape != (dim, 4 if dip else 3):
            raise ValueError('incomplete energy table')
        np.testing.assert_allclose(en[:, -1], en[:, -2]-en[0, -2], atol=2.e-12, rtol=0.)
        row.update(lines=en[:, 0].tolist(), total=en[:, -2].tolist(), matrices=_matrices(text))
        lines = [(i, j) for i, j, label, _ in row['matrices'] if label.startswith('LINES-')]
        if sorted(lines) != sorted((i, j) for i, j, value in edges if np.any(value)):
            raise ValueError('unexpected Lines matrix list')
        dipoles = [(i, j) for i, j, label, _ in row['matrices'] if label == 'DIPOLE-DIPOLE']
        if sorted(dipoles) != (list(combinations(range(n), 2)) if dip else []):
            raise ValueError('unexpected dipole matrix list')
        if dip:
            row['dipolar'] = en[:, 1].tolist()
        row['zeeman'] = []
        for k, direction in enumerate(DIRECTIONS, 1):
            f = d/f'zeeman_energy_{k:03d}.dat'
            axis = np.array(f.read_text().splitlines()[0].split(':')[1].split(), float)
            np.testing.assert_allclose(axis, direction, rtol=0., atol=1.e-12)
            scan = np.loadtxt(f)
            np.testing.assert_allclose(scan[:, 0], FIELDS, atol=5.e-8, rtol=0.)
            if scan.shape != (len(FIELDS), dim+1):
                raise ValueError('incomplete Zeeman table')
            row['zeeman'].append(scan[:, 1:].tolist())
    return dict(sha256=archive['sha256'], cases=inputs)


def _models():
    archive, co = replay()
    return model(co), model(archive['cobalt'])


def setup(row, models, *, polar=False, convention='poly_aniso'):
    """polar=True is a diagnostic transformation restricted to this replay."""
    sites, ops, positions, edges = parameters(row)
    reps = []
    for (n, idx, g), pos in zip(sites, positions, strict=True):
        if idx is None:
            s = aniso._spin((n-1)/2)
            m = aniso.SpinOrbitModel(np.zeros(n), s, (np.array(g)-aniso.GE)[:, None, None]*s)
        else:
            m = models[idx]
        reps.append(aniso.Center(m, n, pos))
    centers = list(aniso.symmetry_centers(reps, ops, convention=convention))
    if polar:
        for i, r in enumerate(np.concatenate(ops)):
            if np.linalg.det(r) < 0:
                c = centers[i]
                m = c.model
                c.model = aniso.SpinOrbitModel(m.energies_cm, -m.spin, -m.orbital)
    return centers, edges, positions[0] is not None


def levels(centers, edges, dipolar):
    h = aniso._product_hamiltonian(centers, edges, dipolar, 4096)[-1]
    return np.linalg.eigvalsh(h)


def evaluate(row, centers, edges, dip):
    table = {(i, j): value for i, j, value in edges}
    result = {}
    for key, pairs, option in [('lines', edges, False), ('dipolar', [], dip), ('total', edges, dip)]:
        if key in row:
            result[key] = abs(levels(centers, pairs, option)-row[key]).max()
    model = aniso.couple(centers, edges, dipolar=dip, excited=False)
    spectra = np.array([[model.levels(b*n) for b in FIELDS] for n in DIRECTIONS])
    result['zeeman'] = abs(spectra-row['zeeman']).max()
    if dip:
        selected = levels(centers, edges, 'exchange')
        result['listed'] = abs(selected-row['total']).max()
        xyz = np.array([c.position for c in centers])*aniso.nist.BOHR
        result['xyz'] = abs(xyz-row['xyz']).max()
    for c, g_axes in zip(centers, row['g_axes'], strict=True):
        values, axes = aniso.main_axes(c.model.moment[:, :c.nstates, :c.nstates])
        native = np.array(g_axes)
        result['g'] = max(result.get('g', 0.), abs(values-native[:, 0]).max())
        # Compare projectors, including the whole tied subspace for isotropic B sites.
        for val in np.unique(values.round(7)):
            ids = values.round(7) == val
            ref, actual = axes[:, ids], native[ids, 1:].T
            error = abs(ref @ ref.T - actual @ actual.T).max()
            result['axes'] = max(result.get('axes', 0.), error)
    for i, j, name, matrix in row['matrices']:
        pair = aniso_exchange.project(centers[i], centers[j], table.get((i, j), 0.),
                                      dipolar=dip, basis='input')
        key = 'D' if name == 'DIPOLE-DIPOLE' else 'J'
        item = pair.dipolar if key == 'D' else pair.exchange
        result[key] = max(result.get(key, 0.), abs(item.matrix_cm-matrix).max())
    return result


def compare(saved):
    models = _models()
    if saved['sha256'] != replay()[0]['sha256']:
        raise ValueError('unrecognized electronic data')
    for name, row in saved['cases'].items():
        if name in ERRORS:
            continue
        inputs = setup(row, models)
        improper = any(np.linalg.det(x) < 0 for x in np.concatenate(parameters(row)[1]))
        physical = evaluate(row, *inputs)
        empirical = evaluate(row, *setup(row, models, polar=True)) if improper else physical
        yield name, physical, empirical


def direct(saved):
    """Controls from printed quantities only, no electronic model or constants."""
    rows = saved['cases']
    identity, inversion = [np.asarray(rows[key]['zeeman']) for key in ('iso_identity', 'iso_inv')]
    j = 1.75
    u = identity[..., -1]-j
    delta = np.hypot(.5*j, u)
    ref = np.stack([.5*j-delta, u*0., u*0., .5*j+delta], axis=-1)
    yield 'inversion_field_error', abs(inversion-ref).max()
    for prefix in ('iso_d_', 'd_'):
        a, b = (rows[prefix+suffix] for suffix in ('inv', 'explicit'))
        np.testing.assert_equal(a['xyz'], b['xyz'])
        for (i, j, name, x), (k, m, tag, y) in zip(a['matrices'], b['matrices'], strict=True):
            if (i, j, name) != (k, m, tag):
                raise ValueError('inconsistent pair')
            yield prefix+name+'_sign_error', abs(np.array(x)+y).max()
    # For three spin halves tr(H^2) = 1/2 sum_ij ||K_ij||^2.
    table = {}
    for i, j, _, matrix in rows['b_open']['matrices']:
        table[i, j] = table.get((i, j), 0.)+np.array(matrix)
    full = sum((k*k).sum() for k in table.values())/2
    listed = full-(table[0, 2]**2).sum()/2
    actual = np.square(rows['b_open']['total']).sum()
    yield 'trace_squared_full_error', abs(full-actual)
    yield 'trace_squared_listed_error', abs(listed-actual)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--prepare', type=Path)
    source.add_argument('--collect', type=Path)
    ap.add_argument('--sources', type=Path, default=Path('.'))
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare, args.sources)
        raise SystemExit(0)
    if args.collect:
        DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'), allow_nan=False)+'\n')
    saved = json.loads(DATA.read_text())
    for k, value in direct(saved):
        print(k, value)
    for name, physical, empirical in compare(saved):
        print(name, 'axial', ' '.join(f'{k}={v:.6g}' for k, v in physical.items()))
        if physical is not empirical:
            print(name, 'polar', ' '.join(f'{k}={v:.6g}' for k, v in empirical.items()))
