"""Compare Dirac velocity response with closed and open-shell ORCA RPA spectra."""
import argparse
import json

import numpy as np

from electrolites import multipole as mp, x2c_spinor as sp
from electrolites._population import host
from .spinor_raman import maximum
from .velocity_response import DATA, reference, sos

KEYS = ('dipole_dipole', 'velocity_static', 'velocity', 'modified_velocity', 'length_velocity')
FREQ = (0., .04, .13j)


def projected_sum(mf):
    """Nonrelativistic trace of the small-component projector on occupied AOs."""
    d = mf.make_rdm1()
    if d.ndim == 3:
        d = d.sum(axis=0)
    p = mf.mol.intor('int1e_ipovlp')
    t = 2.*mf.mol.intor_symmetric('int1e_kin')
    return float(np.einsum('ij,xik,kl,xjl', d, p, np.linalg.inv(t), p, optimize=True))


def _target(case, mf):
    rows = [mp.polarizability(mf, z, velocity=True, tol=1.e-11) for z in FREQ]
    def select(rows):
        return {k: np.stack([r[k] for r in rows]) for k in KEYS}
    return select(rows), select([sos(case, z) for z in FREQ])


def _rows(state, negative, raw=False):
    freq = []
    for x, damp in (([0., .04], 0.), ([0.], .13)):
        r = state.velocity(x, damping=damp, negative=negative, regularize=not raw,
                           fixed_axis=bool(state.mol.spin))
        for i in range(len(x)):
            freq.append({k: host(getattr(r, k)) if k == 'velocity_static'
                         else host(getattr(r, k)[i]) for k in KEYS if getattr(r, k) is not None})
            if not raw:
                freq[-1]['velocity_length'] = host(r.velocity_length[i])
    return {k: np.stack([r[k] for r in freq]) for k in freq[0]}


def compare(name, *, gpu=False, speed=160., branches=(True, False), raw=False):
    case = json.loads(DATA.read_text())[name]
    mf = reference(case)
    mf.set(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError('failed tight spatial SCF')
    shift = projected_sum(mf)
    spatial, orca = _target(case, mf)
    records = {neg: [] for neg in branches}

    def report(u, c, neg):
        def errors(target):
            values = {}
            for k in target:
                if k not in u:
                    continue
                a = u[k]
                # Reversing the spin interchanges response axes for like
                # time parity. The spatial reference is time even.
                reverse = u['velocity_length'] if k == 'length_velocity' else a
                b = .5*(a+reverse.swapaxes(-2, -1))
                offset = shift*np.eye(3) if neg and k in ('velocity_static', 'velocity') else 0.
                values[k] = maximum(b+offset-target[k])
            return values
        return dict(name=name, gpu=gpu, negative=neg, c=c, shift=shift, fixed_axis=bool(mf.mol.spin),
                    spatial=errors(spatial), orca=errors(orca),
                    static=np.diag(u['velocity'][0]).real.tolist(),
                    odd=maximum(u['velocity']-u['velocity'].swapaxes(-2, -1)),
                    mixed_odd=None if raw else
                    maximum(u['length_velocity']-u['velocity_length'].swapaxes(-2, -1)))

    for c in (None, speed, 2.*speed, 4.*speed):
        state = sp.solve(mf.mol, dm0=mf.make_rdm1(), light_speed=c, gpu=gpu,
                         conv_tol=1.e-13, conv_tol_grad=5.e-10, max_cycle=200)
        for neg in branches:
            u = _rows(state, neg, raw)
            yield report(u, state._system.c, neg)
            if c:
                records[neg].append(u)
        del state
    for neg in branches:
        x, y, z = records[neg]
        u = {k: (x[k]-20*y[k]+64*z[k])/45. for k in x}
        yield report(u, 'limit', neg)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', default='water-sto-3g')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--speed', type=float, default=160.)
    p.add_argument('--raw', action='store_true')
    p.add_argument('--branch', choices=['both', 'frozen', 'full'], default='both')
    args = p.parse_args()
    branches = {'both': (True, False), 'frozen': (False,), 'full': (True,)}[args.branch]
    for row in compare(args.name, gpu=args.gpu, speed=args.speed, branches=branches, raw=args.raw):
        print(json.dumps(row), flush=True)
