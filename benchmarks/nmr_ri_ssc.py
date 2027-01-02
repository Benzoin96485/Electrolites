"""Finite Gaussian nuclear moments, complex SCF and self-consistent C-PCM."""
import argparse
import json

import numpy as np

from .mp2_gaussian_moments import AXIS, SPIN, UNIT, WIDTHS, magnetic
from .mp2_ri_vcd import fitted
from .nmr_ri import _density, _reaction, solve, nmr


def finite_moments(m, density, level=4, step=.003):
    """Independent quadrature for both moments and their magnetic field product."""
    (pa, pb, ab), (fa, sa, fb, sb) = magnetic(m, level)
    signs = np.array([1., -1.])[:, None, None]

    def slope(op, spin=True):
        def central(size):
            h = size*op*(signs if spin else 1.)
            return (density(h)-density(-h))/(2*size)
        d = (4*central(step/2)-central(step))/3
        return (d[0]-d[1]) if spin else d.sum(0)

    def trace(a, d):
        return UNIT*np.trace(a @ d).real

    fc = slope(fb)
    sd = np.array([slope(h) for h in sb])
    # FC at A / SD at B and the reverse order are distinct responses.
    cross = trace(fa, np.einsum('x,xij->ij', SPIN, sd))
    reverse = trace(np.einsum('x,xij->ij', AXIS, sa), fc)
    return dict(dso=trace(ab, density(0.).sum(0)), pso=trace(pa, slope(pb, False)),
                fc=(SPIN @ AXIS)*trace(fa, fc), sd=sum(trace(a, d) for a, d in zip(sa, sd)),
                fc_sd=cross+reverse, ab=cross, ba=reverse)


def check(only=False, spin=1, cavity='vacuum', *, level=4, step=.003, gpu=False, method='C-PCM'):
    mf = solve(only, spin, cavity, method=method)
    m = mf.mol
    j = m.intor('int2e') if only is None else fitted(m, mf.with_df.auxbasis)
    k = m.intor('int2e') if only else j
    reaction = _reaction(mf, m, cavity)(np.eye(m.nao))
    dm = np.asarray(mf.make_rdm1(), dtype=complex)
    if dm.ndim == 2:
        dm = np.stack((.5*dm, .5*dm))
    h, s = mf.get_hcore(), mf.get_ovlp()

    def density(op):
        return _density(m, dm, h+op, s, j, k, reaction)
    ref = finite_moments(m, density, level, step)
    active = solve(only, spin, cavity, True, method=method) if gpu else mf
    x = nmr.spin_spin(active, pairs=[(0, 1)], magnetization=dict(enumerate(WIDTHS)), tol=1.e-11)
    out = dict(only_dfj=only, spin=spin, cavity=cavity, level=level, step=step, gpu=gpu)
    for term, value in ref.items():
        out[term+'_value'] = float(value)
        if term in x['K']:
            out[term] = float(abs(value-SPIN @ x['K'][term][0] @ AXIS))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only', action='store_true')
    cli.add_argument('--spin', type=int, choices=(0, 1), default=1)
    cli.add_argument('--cavity', choices=('vacuum', 'gaussian'), default='vacuum')
    cli.add_argument('--level', type=int, default=4)
    cli.add_argument('--step', type=float, default=.003)
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
