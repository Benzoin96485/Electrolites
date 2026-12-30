"""ORCA finite-field energy and relaxed dipole tests for the static CIS response."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .tda_hessian_orca import DATA as HESSIAN

DATA = Path(__file__).with_name('data')/'tda_response_orca7.json'
AXES = ('x', 'y', 'z', 'xy', 'xz', 'yz')
CASES = ('hf-s1', 'hf-s2', 'hf-t1')
STEPS = (1.e-3, 5.e-4)


def inputs():
    for name in CASES:
        # Tighten the response using the same settings as the EnGrad
        # displacements in the Cartesian Hessian controls.
        text = HESSIAN['cases']['water-hf-s1']['probe']['input'].replace(' Freq ', ' EnGrad ')
        if name.endswith('s2'):
            text = text.replace(' IRoot 1\n', ' IRoot 2\n')
        if name.endswith('t1'):
            text = text.replace('Triplets false', 'Triplets true')
            text = text.replace('IRootMult Singlet', 'IRootMult Triplet')
        yield name, text
        for axis in AXES:
            for j, step in enumerate(STEPS):
                for sign in (-1, 1):
                    field = ','.join(f'{sign*step if label in axis else 0:.7f}' for label in 'xyz')
                    deck = text.replace('%scf\n', f'%scf\n EField {field}\n EFieldOrigin 0,0,0\n')
                    yield f'{name}-{axis}-{sign*(j+1)}', deck


def _vectors(folder, row, mult, index, mol):
    """Select by spin and energy, not the global index or JSON's first state.

    In this T1 job orca_2json exports S1. The .cis records for all four
    triplets share the same integer state label, but their four energies
    match the triplet sector of the property file in increasing order.
    """
    from .cas_xray import orbitals

    data = json.loads((folder/'calc.json').read_text())
    c = orbitals(mol, data)
    n = mol.nelectron//2
    count = 4 if mult == 1 else 8
    record = np.dtype([('label', '<6i4'), ('e', '<2f8'), ('a', '<f8', (n, mol.nao-n))])
    raw = (folder/'calc.cis').read_bytes()
    if (len(raw) != 36 + count*record.itemsize or list(np.frombuffer(raw, '<i4', 9))
            != [count, 0, n-1, n, mol.nao-1, -1, -1, -1, -1]):
        raise ValueError(f'{folder}: unexpected CIS layout')
    sectors = np.frombuffer(raw, record, offset=36)
    roots = sectors[sectors['label'][:, 2] == mult]
    x = roots['a']
    if len(x) != 4:
        raise ValueError(f'{folder}: incomplete spin sector')
    a = x[index]
    i, j = np.unravel_index(np.argmax(abs(a)), a.shape)
    gram = x.reshape(4, -1) @ x.reshape(4, -1).T
    if (not np.allclose(roots['e'][:, 0], row['sector'], atol=1.e-10, rtol=0.)
            or not np.allclose(gram, np.eye(4), atol=1.e-8, rtol=0.)
            or row['pair'] != [f'{i}a', f'{j+n}a'] or abs(row['weight']-a[i, j]**2) > 1.e-5):
        raise ValueError(f'{folder}: inconsistent roots')
    return c, x/np.sqrt(2.)


def _moments(folder, deck, *, mode='CIS'):
    text = (folder/'calc.out').read_text()
    field = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', text)
    if ' EField ' in deck:
        (components, origin), = field
        expected = [float(v) for v in deck.split(' EField ')[1].splitlines()[0].split(',')]
        if list(map(float, components.split())) != expected or list(map(float, origin.split())) != [0.]*3:
            raise ValueError(f'{folder}: different applied field or origin')
    elif field:
        raise ValueError(f'{folder}: unexpected field')
    dip = (folder/'calc.property.txt').read_text().split('$'+mode+'_Dipole_Moment\n')[1].split('$End')[0]

    def array(label):
        lines = dip.split('&dipole'+label+' [')[1].splitlines()
        return np.array([float(x.split()[1]) for x in lines[3:6]])

    total = array('Total')
    printed = np.array(text.rsplit('Total Dipole Moment', 1)[1].splitlines()[0].split()[1:], float)
    if ('"Relaxed density"' not in dip or not np.all(np.isfinite(total))
            or np.max(abs(total-printed)) > 5.1e-10
            or np.max(abs(array('ElecContrib')+array('NucContrib')-total)) > 1.e-12):
        raise ValueError(f'{folder}: inconsistent relaxed dipole')
    return total.tolist()


def audit(path):
    """Recover energies, relaxed moments and gradients for all 75 jobs."""
    from electrolites._ic_subspace import _singles
    from .cas_xray import molecule
    from .triplet_cpcm_orca import read

    rows = {}
    for label, deck in inputs():
        name = label[:5]
        mult = 1 if name[-2] == 's' else 3
        index = int(name[-1])-1
        folder = Path(path)/label
        row = read(folder, name+'-vactda', deck)
        if label == name:
            mol = molecule(deck, 'def2-svp')
            s = mol.intor_symmetric('int1e_ovlp')
        c, x = _vectors(folder, row, mult, index, mol)
        if label == name:
            c0, x0 = c, x[index]
        project = _singles(c0.T @ s @ c, mol.nelectron//2, mult == 1)
        overlaps = abs(np.einsum('ia,kia->k', x0, project(x)))
        if overlaps.argmax() != index or overlaps[index] < .95:
            raise ValueError(f'{folder}: state changed, overlaps {overlaps}')
        rows[label] = dict(energy=row['energy'], gradient=row['gradient'], dipole=_moments(folder, deck),
                           gap=row['gap'], overlap=float(overlaps[index]),
                           other=float(np.max(np.delete(overlaps, index))))
    return rows


def _matrix(directional):
    """Reconstruct a symmetric Hessian from three axes and three sums."""
    h = np.diag(directional[:3])
    for (i, j), value in zip(zip(*np.triu_indices(3, 1)), directional[3:], strict=True):
        h[i, j] = h[j, i] = .5*(value-h[i, i]-h[j, j])
    return h


def estimates(rows, name):
    """Return two centered differences followed by their Richardson estimate."""
    e0 = rows[name]['energy']
    values = []
    for j, step in enumerate(STEPS, 1):
        plus = [rows[f'{name}-{axis}-{j}'] for axis in AXES]
        minus = [rows[f'{name}-{axis}--{j}'] for axis in AXES]

        def get(key, sign=-1):
            return np.array([row[key] for row in plus]) + sign*np.array([row[key] for row in minus])

        values.append(dict(dipole=-get('energy')[:3]/(2*step),
                           energy_response=_matrix((2*e0-get('energy', 1))/step**2),
                           response=get('dipole')[:3].T/(2*step),
                           dipole_derivative=-get('gradient')[:3].T/(2*step)))
    values.append({k: (4*values[1][k]-v)/3 for k, v in values[0].items()})
    return values


def archive():
    return json.loads(DATA.read_text())


def report(rows):
    for name in CASES:
        selected = [row for k, row in rows.items() if k.startswith(name)]
        r = estimates(rows, name)[-1]
        yield dict(case=name, gap=min(x['gap'] for x in selected),
                   overlap=min(x['overlap'] for x in selected), other=max(x['other'] for x in selected),
                   dipole=float(np.max(abs(r['dipole']-rows[name]['dipole']))),
                   reciprocity=float(np.max(abs(r['response']-r['response'].T))),
                   second=float(np.max(abs(r['response']-r['energy_response']))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument('--audit', type=Path)
    opt.add_argument('--collect', type=Path)
    opt.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for label, deck in inputs():
            folder = args.inputs/label
            folder.mkdir(exist_ok=True, parents=True)
            with (folder/'calc.inp').open('x') as f:
                f.write(deck)
    else:
        data = archive() if not (args.audit or args.collect) else audit(args.audit or args.collect)
        if args.collect:
            DATA.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        if args.audit:
            saved = archive()
            if data.keys() != saved.keys():
                raise ValueError('archive jobs changed')
            for key, row in data.items():
                for field, value in row.items():
                    np.testing.assert_allclose(value, saved[key][field], atol=1.e-12, rtol=0.)
        for record in report(data):
            print(json.dumps(record))
