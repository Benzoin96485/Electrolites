"""POLY_ANISO local-basis expansion and virtual transitions. See M3_POLY_ANISO_VIRTUAL.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso import numbers
from benchmarks.aniso_symmetry import DATA as SYMM, DIRECTIONS, _models
from benchmarks.aniso_zeeman import replay
from electrolites import aniso, aniso_virtual as av

DATA = SYMM.with_name('aniso_virtual_orca7.json')
# A is CoH2, B is CoCl4(2-). Last columns are J in cm^-1 and the dipolar switch.
CASES = {
    'ab22': ('ab', 2, 2, -1., False), 'ab24': ('ab', 2, 4, -1., False),
    'ab42': ('ab', 4, 2, -1., False), 'ab44': ('ab', 4, 4, -1., False),
    'ab66': ('ab', 6, 6, -1., False), 'ab88': ('ab', 8, 8, -1., False),
    'ab12': ('ab', 12, 12, -1., False), 'bb24': ('bb', 2, 4, -1., False),
    'bb44': ('bb', 4, 4, -1., False), 'bb44d': ('bb', 4, 4, -.5, True),
    'bb44z': ('bb', 4, 4, 0., False), 'ferro': ('ab', 4, 4, 1., False),
    'strong': ('ab', 4, 4, -2.5, False),
    **{f'weak_{k}': ('ab', 4, 4, -k/8, False) for k in (1, 2, 4)},
}
FIELDS = np.array([.001, .051, .101])


def settings(tag, n1, n2, j, dip):
    coordinates = 'COOR\n 0.0 0.0 0.0\n 4.12 1.43 -2.65\n' if dip else ''
    return f"""&POLY_ANISO
NNEQ
 2 T
 1 1
 {n1} {n2}
PAIR
 1
 1 2 {j}
{coordinates}TINT
 1.5 8.5 3
HINT
 0.001 0.101 3
TMAG
 2 2.5 8.5
ERAT
 1.0
MAVE
 1 3
ZEEM
 3
 1 0 0
 0 0 1
 1 -2 3
PRLV
 2
End of Input
"""


def prepare(root, sources):
    archive, _ = replay()
    files = [(sources/f'{stem}.CASSCF.anisofile').read_bytes() for stem in ('co', 'cobalt')]
    if [hashlib.sha256(data).hexdigest() for data in files] != archive['sha256']:
        raise ValueError('unexpected electronic inputs')
    for name, case in CASES.items():
        path = root/name
        path.mkdir(parents=True)
        (path/'poly.in').write_text(settings(*case))
        for i, key in enumerate(case[0], 1):
            (path/f'aniso_{i}.input').write_bytes(files['ab'.index(key)])


def collect(root):
    archive, _ = replay()
    result = dict(sha256=archive['sha256'], cases={})
    for name, case in CASES.items():
        path = root/name
        text = (path/'poly.out').read_text()
        status = int((path/'poly.status').read_text())
        actual = (path/'poly.in').read_text()
        n = case[1]*case[2]
        if (status or 'POLY_ANISO ENDED  OK' not in text or actual != settings(*case)
                or f'included  {n} exchange states' not in text):
            raise ValueError(f'missing output or incorrect controls for {name}')
        for i, key in enumerate(case[0], 1):
            digest = hashlib.sha256((path/f'aniso_{i}.input').read_bytes()).hexdigest()
            if digest != archive['sha256']['ab'.index(key)]:
                raise ValueError('inconsistent electronic data')
        rows = text.split('EigenValues of the Magnetic Interaction')[1].split('EigenVectors')[0]
        table = np.array([numbers(x) for x in rows.splitlines() if re.match(r'^\s+\d+\s+\|', x)])
        if table.shape != (n, 4 if case[-1] else 3):
            raise ValueError('incomplete spectrum')
        np.testing.assert_allclose(table[:, -1], table[:, -2]-table[0, -2], atol=2.e-11, rtol=0.)
        fields = []
        for i, axis in enumerate(DIRECTIONS, 1):
            f = path/f'zeeman_energy_{i:03d}.dat'
            direction = np.array(f.read_text().splitlines()[0].split(':')[1].split(), float)
            np.testing.assert_allclose(direction, axis, atol=1.e-12, rtol=0.)
            values = np.loadtxt(f)
            if values.shape != (len(FIELDS), n+1) or not np.isfinite(values).all():
                raise ValueError('incomplete Zeeman data')
            np.testing.assert_allclose(values[:, 0], FIELDS, atol=1.e-10, rtol=0.)
            fields.append(values[:, 1:].tolist())
        result['cases'][name] = dict(input=actual, status=status, total=table[:, -2].tolist(),
                                     zeeman=fields)
    return result


def setup(models, case):
    tag, n1, n2, j, dip = case
    coords = np.array([[0., 0., 0.], [4.12, 1.43, -2.65]])/aniso.nist.BOHR
    centers = [aniso.Center(models['ab'.index(key)], dim, pos) for key, dim, pos in
               zip(tag, [n1, n2], coords, strict=True)]
    return centers, [(0, 1, j)], dip


def compare(saved):
    """Compare each native result to direct diagonalization with the same basis."""
    archive, _ = replay()
    if saved['sha256'] != archive['sha256'] or set(saved['cases']) != set(CASES):
        raise ValueError('mismatched archive')
    models = _models()
    for name, case in CASES.items():
        row = saved['cases'][name]
        sites, edges, dip = setup(models, case)
        h = aniso._product_hamiltonian(sites, edges, dip, 4096)[-1]
        m = aniso.couple(sites, edges, dipolar=dip, excited=False)
        energies = np.linalg.eigvalsh(h)
        fields = np.array([[m.levels(n*b) for b in FIELDS] for n in DIRECTIONS])
        yield name, abs(energies-row['total']).max(), abs(fields-row['zeeman']).max()


def reduction(case, row, retained=(2, 2)):
    """Errors against expanded native tables, including field-dependent virtual mixing."""
    sites, edges, dip = setup(_models(), case)
    r = av.downfold(sites, retained, edges, dipolar=dip)
    n = len(r.projected_cm)
    projected = np.linalg.eigvalsh(r.projected_cm)
    reference = np.array(row['total'][:n])
    reduced = []
    for axis in DIRECTIONS:
        levels = [av.downfold(sites, retained, edges, dipolar=dip, field=b*axis).levels_cm
                  for b in FIELDS]
        reduced.append(levels-r.levels_cm[0])
    error = abs(np.array(reduced)-np.array(row['zeeman'])[..., :n])
    return abs(projected-reference).max(), abs(r.levels_cm-reference).max(), error.max()


def growth(saved):
    for name, case in CASES.items():
        if name in ('ab22', 'strong'):
            continue
        for retained in [(2, 2), (2, 4)]:
            if retained == (2, 4) and name not in ('ab44', 'ab66', 'ab88', 'ab12'):
                continue
            errors = reduction(case, saved['cases'][name], retained)
            yield name, retained, errors


def all_states():
    """Check remote virtual states against the 1600-dimensional product."""
    from scipy.linalg import eigvalsh

    models = _models()
    sites, edges, _ = setup(models, ('ab', 40, 40, -1., False))
    h = aniso._product_hamiltonian(sites, edges, False, 1600)[-1]
    exact = eigvalsh(h, subset_by_index=(0, 7), overwrite_a=True)
    del h
    for size in (4, 8, 12, 20, 40):
        expanded, edges, _ = setup(models, ('ab', size, size, -1., False))
        for keep in ((2, 2), (2, 4)):
            r = av.downfold(expanded, keep, edges, max_states=1600)
            levels = r.levels_cm
            reference = exact[:len(levels)]
            yield (size, keep, abs(np.linalg.eigvalsh(r.projected_cm)-reference).max(),
                   abs(levels-reference).max())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--all-states', action='store_true')
    group.add_argument('--collect', type=Path)
    group.add_argument('--prepare', type=Path)
    ap.add_argument('--sources', type=Path)
    args = ap.parse_args()
    if args.all_states:
        print('Compared to 40 x 40 direct (cm^-1), projected and second-order')
        for size, keep, bare, second in all_states():
            print(f'{size:2} {keep} {bare:.7g} {second:.7g}')
    elif args.prepare:
        if not args.sources:
            ap.error('--prepare needs --sources')
        prepare(args.prepare, args.sources)
    else:
        if args.collect:
            data = collect(args.collect)
            DATA.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
        rows = json.loads(DATA.read_text())
        print('Full-space maximum errors against native absolute and Zeeman tables (cm^-1)')
        for label, e, field in compare(rows):
            print(f'{label:10} {e:.6g} {field:.6g}')
        print('Low states vs native (cm^-1), projected, second-order, field second-order')
        for label, dims, metrics in growth(rows):
            print(f'{label:10} {dims}', *(f'{v:.6g}' for v in metrics))
