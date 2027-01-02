"""Compare static MP2 fourth derivatives to ORCA 7 finite-field response."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.mp2_raman_orca import CASES, deck, extract_field
from benchmarks.mp2_vcd import reference
from electrolites import mp2_hyper_raman as hr

DATA = Path(__file__).with_name('data')/'mp2_hyper_raman_orca7.json'
H = .003
NODES = (-4, -3, -2, -1, 1, 2, 3, 4)


def fields():
    """Ten independently selected directions, including a general mixed probe."""
    yield from np.eye(3)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for sign in (-1, 1):
            yield np.eye(3)[a]*.6+sign*np.eye(3)[b]*.8
    yield np.array([1., -2., 2.])/3


def inputs():
    for name in CASES:
        for index, u in enumerate(fields()):
            for k in NODES:
                tag = f'{name}-{index}-{k}'
                yield tag, deck(name, field=k*H*u)
                for prefix, factor in [('strict', 1.), ('wide', 1.5)]:
                    if prefix == 'wide' and index != 9:
                        continue
                    txt = deck(name, field=k*H*factor*u)
                    yield prefix+'-'+tag, txt.replace(
                        'TolE 1e-12 TolG 1e-8 TolErr 1e-9 TolX 1e-8 TolMaxP 1e-9 TolRMSP 1e-10',
                        'TolE 5e-13 TolG 1e-10 TolErr 1e-11 TolX 1e-10 TolMaxP 1e-11 TolRMSP 1e-12')


def _property(text, group, key, width):
    matches = []
    for block in text.split('$'+group+'\n')[1:]:
        block = block.split('$End')[0]
        if '"MP2"' in block and '"Relaxed density"' in block:
            lines = block.split('&'+key+' ')[1].splitlines()[3:6]
            matches.append([list(map(float, line.split()[1:])) for line in lines])
    if np.shape(matches) != (1, 3, width) or not np.isfinite(matches).all():
        raise ValueError(f'missing or ambiguous {group}')
    return np.array(matches[0])


def extract(root):
    records = {}
    for tag, expected in inputs():
        name = tag.removeprefix('strict-').removeprefix('wide-').split('-')[0]
        path = root/tag
        text = (path/'calc.out').read_text()
        if ((path/'calc.inp').read_text() != expected or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text or int((path/'status').read_text())):
            raise ValueError(f'incorrect ORCA run {path}')
        row = extract_field(path, text, name)
        row['residual'] = float(re.findall(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', text)[-1])
        # The last few printed digits strongly affect a third difference.
        props = (path/'calc.property.txt').read_text()
        mu = _property(props, 'MP2_Dipole_Moment', 'dipoleTotal', 1).ravel()
        np.testing.assert_allclose(mu, row['dipole'], rtol=0, atol=5.1e-10)
        row['dipole'] = mu.tolist()
        if 'alpha' in row:
            a = _property(props, 'MP2_Polarizability', 'rawCartesian', 3)
            np.testing.assert_allclose(a, row['alpha'], rtol=0, atol=5.1e-6)
            row['alpha'] = a.tolist()
        records[tag] = row
    return records


def compare(data, name, gpu=False):
    from math import factorial

    xyz, basis, frozen = CASES[name]
    a = hr.tensors(reference(xyz, basis, gpu=gpu), frozen=frozen)
    x = np.array(NODES, dtype=float)
    vand = np.vander(x, increasing=True).T
    def sample(index, u, prefix='', step=H):
        rows = [data[f'{prefix}{name}-{index}-{k}'] for k in NODES]

        def diff(key, order):
            coef = np.linalg.solve(vand, np.eye(len(x))[order])
            coef = .5*(coef+(-1)**order*coef[::-1])
            vals = np.asarray([row[key] for row in rows])
            return np.einsum('k,k...->...', coef, vals-vals.mean(axis=0))*factorial(order)/step**order

        d3 = np.einsum('...ijk,i,j,k->...', a['derivative'], u, u, u)
        g3 = np.einsum('aijk,i,j,k->a', a['gamma'], u, u, u)
        err = dict(gradient=d3.ravel()+diff('gradient', 3), dipole=g3-diff('dipole', 3),
                   energy=g3 @ u+diff('energy', 4))
        if not frozen:
            err['alpha'] = np.einsum('abij,i,j->ab', a['gamma'], u, u)-diff('alpha', 2)
        err['scf'] = max(row['residual'] for row in rows)
        return {k: float(np.max(abs(v))) for k, v in err.items()}

    def scan(prefix):
        scans = [sample(i, u, prefix) for i, u in enumerate(fields())]
        return {k: max(d[k] for d in scans) for k in scans[0]}, scans[-1]

    base, oblique = scan('')
    tight, strict = scan('strict-')
    return dict(case=name, gpu=gpu, standard=base, **tight, oblique=oblique,
                strict=strict, wide=sample(9, list(fields())[-1], 'wide-', step=1.5*H))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--case', nargs='+', choices=CASES, default=list(CASES))
    args = parser.parse_args()
    if args.write:
        for tag, deck_in in inputs():
            path = args.write/tag
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(deck_in)
        return
    data = extract(args.read) if args.read else json.loads(DATA.read_text())
    if args.save:
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    for key in args.case:
        print(json.dumps(compare(data, key, args.gpu), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
