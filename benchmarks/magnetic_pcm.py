"""Self-consistent complex fields for magnetic properties in dielectric models."""
import argparse
import json

import numpy as np

from . import nmr_ri, nmr_ri_ssc
from .mp2_london_magnetizability import differentiate
from electrolites import magnetizability as mag, nmr

METHODS = ('COSMO', 'IEF-PCM', 'SS(V)PE')
FIT = {'direct': None, 'ri-j': True, 'ri-jk': False}
CASES = [(model, fit, int(i != j)) for i, model in enumerate(METHODS) for j, fit in enumerate(FIT)]
TERMS = ('dso', 'pso', 'fc', 'sd', 'fc_sd')


def check(method, fit, spin, *, step=.005):
    only = FIT[fit]
    mf = nmr_ri.solve(only, spin, 'gaussian', method=method)
    pcm = mf.with_solvent._intermediates
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    zero, axes, values = differentiate(nmr_ri._solve_field(mf, 'gaussian', curvature=True), step)
    a = mag.magnetizability(mf)
    b = mag.spin_rotation(mf)
    c = mag.rotational_g(mf)
    x = nmr.shielding(mf, points=nmr_ri.POINT, magnetization=2.5)
    y = nmr_ri.currents(mf, 'gaussian', nmr_ri.POINT, 2.5)
    s = nmr.shielding(mf)
    j = nmr_ri_ssc.check(only, spin, 'gaussian', method=method)
    out = dict(method=method, fit=fit, spin=spin, step=step, zero=float(abs(zero[0]-mf.e_tot)),
               charge=float(abs(pcm['q_sym']-pcm['q']).max()),
               shielding=float(abs(x['total'][0]-y).max()),
               spin_rotation=float(abs(s['total'].transpose(0, 2, 1)-b['shielding']).max()),
               rotational=float(abs(c['magnetizability']-a['total']).max()),
               **{t: j[t] for t in TERMS})
    for key, ref in zip(('total', 'explicit', 'response'), (*values, values[0]-values[1])):
        out[key] = float(abs(np.einsum('vi,ij,vj->v', axes, a[key], axes)-ref).max())
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=METHODS)
    cli.add_argument('--fit', choices=FIT)
    cli.add_argument('--step', type=float, default=.005)
    args = cli.parse_args()
    for row in CASES:
        if (not args.method or row[0] == args.method) and (not args.fit or row[1] == args.fit):
            print(json.dumps(check(*row, step=args.step), allow_nan=False), flush=True)
