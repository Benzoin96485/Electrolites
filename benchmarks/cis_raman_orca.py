"""ORCA 7.0.0 gradient probes for static CIS polarizability derivatives."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import tda_ir_orca as ir
from . import tda_response_orca as fields

DATA = Path(__file__).with_name('data')/'cis_raman_orca7.json'
LIH = tuple(f'lih-s{i}' for i in ir.MINIMA)
CASES = (*LIH, *fields.CASES)
LSTEPS = (4.e-4, 2.e-4, 1.e-4)
WSTEPS = (*fields.STEPS, 2.5e-4)


def inputs():
    """Include the centers and six signed fields for each direction on LiH."""
    lih = dict(ir.all_inputs())
    water = dict(fields.inputs())
    for name in CASES:
        if name in LIH:
            base = lih[name+'-g0']
            steps = enumerate(LSTEPS, 1)
        else:
            base = water[name]
            steps = [(3, WSTEPS[-1])]
        yield name, base
        for j, step in steps:
            for axis in fields.AXES:
                for sign in (-1, 1):
                    f = ','.join(f'{sign*step:.7f}' if c in axis else '0' for c in 'xyz')
                    deck = base.replace('%scf\n', f'%scf\n EField {f}\n EFieldOrigin 0,0,0\n')
                    yield f'{name}-{axis}-{j*sign}', deck


def audit(path):
    """Check all 113 jobs including reused centers and axial LiH fields."""
    from electrolites._ic_subspace import _singles
    from .cas_xray import molecule
    from .triplet_cpcm_orca import read

    rows = {}
    for tag, deck in inputs():
        name = next(k for k in CASES if k == tag or tag.startswith(k+'-'))
        folder = Path(path)/tag
        if tag == name:
            mol = molecule(deck, 'def2-svp')
            s = mol.intor_symmetric('int1e_ovlp')
        if name in LIH:
            text, e, ground = ir._job(folder, deck, name[-2:])
            (_, c, x), record = ir._probe(folder, deck, text, e, ground, mol, name[-2:])
            data = (folder/'calc.engrad').read_text().split('#')
            gradient = list(map(float, data[9].split()))
            if len(gradient) != 6 or gradient[-1] != record['slope']:
                raise ValueError(f'{folder}: unexpected gradient')
            # The selected LiH singlet and its CIS vector are both
            # explicitly identified in the orbital export.
            gap = record['gap']
        else:
            record = read(folder, name+'-vactda', deck)
            mult = 1 if name[-2] == 's' else 3
            index = int(name[-1])-1
            c, vectors = fields._vectors(folder, record, mult, index, mol)
            x = vectors[index]
            e, gradient, gap = record['energy'], record['gradient'], record['gap']
        if tag == name:
            c0, x0 = c, x
        project = _singles(c0.T @ s @ c, mol.nelectron//2, name[-2] == 's')
        overlap = abs(float(np.sum(x0*project(x))))
        if overlap < .99 or not np.isfinite(overlap):
            raise ValueError(f'{folder}: state overlap {overlap}')
        rows[tag] = dict(energy=e, gradient=gradient, dipole=fields._moments(folder, deck),
                         gap=gap, overlap=overlap)
    return rows


def archive():
    return json.loads(DATA.read_text())


def estimates(rows, name, observable='gradient'):
    """Field curvature of the force (Raman) or relaxed dipole (beta)."""
    if observable not in ('gradient', 'dipole'):
        raise ValueError('expected gradient or dipole')
    steps = LSTEPS if name in LIH else WSTEPS
    if name not in LIH:
        old = fields.archive()
        np.testing.assert_allclose(rows[name][observable], old[name][observable], atol=1.e-10, rtol=0.)
        rows = {**old, **rows}
    g0 = np.array(rows[name][observable])
    out = []
    for j, h in enumerate(steps, 1):
        p, m = (np.array([rows[f'{name}-{axis}-{k}'][observable] for axis in fields.AXES])
                for k in (j, -j))
        curvatures = ((g0-p)+(g0-m))/h**2
        if observable == 'dipole':
            curvatures *= -1
        out.append(np.array([fields._matrix(v) for v in curvatures.T]))
    return out + [(4*b-a)/3 for a, b in zip(out, out[1:])]


def axial_dipoles(name):
    """Independent LiH mixed derivative of the relaxed dipole with R and F_z."""
    rows = ir.archive()
    out = []
    for k in (4, 2, 1):
        def delta(n):
            return rows[f'{name}-f{n}-g{k}']['dipole']-rows[f'{name}-f{n}-g{-k}']['dipole']
        out.append((delta(k)-delta(-k))/(4*.001*k*.0001*k))
    return out + [(4*b-a)/3 for a, b in zip(out, out[1:])]


def report(rows):
    for name in CASES:
        m = estimates(rows, name)
        selected = [r for k, r in rows.items() if k.startswith(name)]
        if name not in LIH:
            selected += [r for k, r in fields.archive().items() if k.startswith(name)]
        result = dict(case=name, gap=min(r['gap'] for r in selected),
                      overlap=min(r['overlap'] for r in selected),
                      change=float(np.max(abs(m[-1]-m[-2]))),
                      translation=float(np.max(abs(m[-1].reshape(-1, 3, 3, 3).sum(axis=0)))))
        if name in LIH:
            result.update(dipoles=axial_dipoles(name), gradients=[float(a[5, 2, 2]) for a in m])
        yield result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument('--inputs', type=Path)
    opt.add_argument('--collect', type=Path)
    opt.add_argument('--audit', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for name, deck in inputs():
            folder = args.inputs/name
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'calc.inp').write_text(deck)
    else:
        data = audit(args.audit or args.collect) if args.audit or args.collect else archive()
        if args.collect:
            DATA.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        if args.audit:
            saved = archive()
            if data.keys() != saved.keys():
                raise ValueError('archive jobs changed')
            for key, row in data.items():
                for field, value in row.items():
                    np.testing.assert_allclose(value, saved[key][field], atol=1.e-11, rtol=0.)
        for record in report(data):
            print(json.dumps(record, allow_nan=False))
