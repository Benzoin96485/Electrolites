"""Nonrelativistic limit of spinor QField energies, moments and electric response."""
import argparse
import json

import numpy as np
from pyscf.data.nist import BOHR

from electrolites import x2c_spinor as sp, spinor_multipole as sm
from electrolites._population import host
from . import multipole as mp


def _cases():
    rows = json.loads(mp.DATA.read_text())['cases']
    return {name: rows['h2o-rhf-'+name] for name in ('stat', 'real', 'imag', 'q', 'both')}


def _errors(rows):
    ref = _cases()
    errors = {}
    for name, row in rows.items():
        for key in row:
            errors[name+'_'+key] = float(np.max(abs(np.asarray(row[key])-ref[name][key])))
    return errors


def calculate(speed=None, gpu=False, output=None):
    ref = _cases()
    origin = mp._vector(ref['stat']['input'], 'Origin')/BOHR
    mf = mp.reference(ref['stat'])
    rows = {}

    def solve(name):
        deck = ref[name]['input']
        if not np.array_equal(origin, mp._vector(deck, 'Origin')/BOHR):
            raise ValueError('reference origins changed')
        q = mp._vector(deck, 'QField')
        field = mp._vector(deck, 'EField')
        return sp.solve(mf.mol, light_speed=speed, gpu=gpu, origin=origin, qfield=q,
                        field=np.zeros(3) if field is None else field, dm0=mf.make_rdm1(),
                        conv_tol=1.e-13, conv_tol_grad=5.e-10)

    state = solve('stat')
    speed = state._system.c
    for name in ('stat', 'real', 'imag'):
        row = ref[name]
        w = row['frequency']
        result = state.multipole(0. if row['imaginary'] else w,
                                 damping=w if row['imaginary'] else 0.)
        data = {}
        for k, v in row.items():
            if isinstance(v, list) and k != 'velocity':
                t = host(getattr(result, k))
                if np.max(abs(t.imag)) > 2.e-7:
                    raise ArithmeticError(f'complex spin-free {name} {k}')
                data[k] = t.real.copy()
        rows[name] = data
    del result, state
    for name in ('q', 'both'):
        state = solve(name)
        m = sm.moments(state)
        rows[name] = dict(energy=state.e_tot, dipole=m['dipole'], quadrupole=m['quadrupole'])
        del state
    if output:
        np.savez(output, speed=speed, **{k+'_'+key: v for k, row in rows.items()
                                        for key, v in row.items()})
    return dict(c=speed, gpu=gpu, **_errors(rows))


def extrapolate(paths):
    with np.load(paths[0]) as f:
        keys = set(f.files)-{'speed'}
    arrays, speeds = [], []
    for path in paths:
        with np.load(path) as f:
            arrays.append({k: f[k] for k in keys})
            speeds.append(float(f['speed']))
    if len(speeds) != 3 or len(set(speeds)) != 3:
        raise ValueError('three distinct speeds required')
    z = (min(speeds)/np.array(speeds))**2
    a = np.linalg.solve(np.array([np.ones(3), z, z*z]), [1., 0., 0.])
    rows = {}
    for k in sorted(keys):
        name, key = k.split('_', 1)
        rows.setdefault(name, {})[key] = sum(u*r[k] for u, r in zip(a, arrays, strict=True))
    return dict(speeds=speeds, **_errors(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--speed', type=float)
    p.add_argument('--output')
    p.add_argument('--extrapolate', nargs=3)
    args = p.parse_args()
    if args.extrapolate:
        print(json.dumps(extrapolate(args.extrapolate)))
    else:
        print(json.dumps(calculate(args.speed, args.gpu, args.output)))
