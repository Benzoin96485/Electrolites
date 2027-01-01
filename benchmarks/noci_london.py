"""Differentiate a small dense spinor CI pencil by explicit permutations."""
import argparse
from itertools import permutations
import json
import time

import numpy as np
import scipy.linalg as la

from electrolites import spinor_noci as ci, x2c_spinor as sp
from electrolites._population import host
from . import spinor_london as ref, spinor_noci
from .spinor_doublet import maximum


def _roots(c, s, h):
    """Symmetric orthogonalization in the fixed zero-field root coordinates."""
    eig, vec = la.eigh(c.conj().T@s@c)
    if eig.min() <= 0:
        raise ValueError('displaced overlap indefinite')
    u = c@((vec/np.sqrt(eig))@vec.conj().T)
    return u.conj().T@h@u


def _direction(s, h, v, ds, dh, dv, center):
    """Differentiate every factor of each occupied permutation explicitly."""
    n = len(s)
    i = np.arange(n)
    j = np.array(list(permutations(i)))
    sign = np.linalg.det(np.eye(n)[j])
    w = s[i, j]
    dw = ds[:, i, j]

    def product(ids):
        value = np.ones(len(sign), dtype=complex)
        change = np.zeros((3, len(sign)), dtype=complex)
        for r in ids:
            change *= w[:, r]
            change += value*dw[..., r]
            value *= w[:, r]
        return value, change

    metric = product(i)[1]
    energy = -center*metric
    for p in i:
        jp = j[:, p]
        x, dx = product(i[i != p])
        energy += x*dh[:, p, jp]+dx*h[p, jp]
        for q in i[:p]:
            jq = j[:, q]
            x, dx = product(i[(i != p) & (i != q)])
            energy += x*dv[:, p, jp, q, jq]+dx*v[p, jp, q, jq]
    return energy@sign, metric@sign


def reference(state, gauge='london', balance='rmb', origin=None, step=.002):
    """Full signed matrices, perturbing the integral tangent before building H, S."""
    sys = state._system
    m = sys.mol
    london, rmb = gauge == 'london', balance == 'rmb'
    xyz = m.atom_coords()
    middle = np.average(xyz, axis=0, weights=m.atom_charges())
    if london:
        m = m.set_geom_(xyz-middle, unit='Bohr', symmetry=False, inplace=False)
        origin = np.zeros(3)
    elif origin is None:
        origin = middle
    t = np.vstack(m.sph2spinor_coeff())
    u = la.block_diag(t, t)
    occ = u.conj().T@host(state.generators)
    e0 = state.energies[0]
    with m.with_common_orig(origin):
        s, h, ds, dh = ref._one(m, sys.c, london, rmb)
        g, dg = ref._eri(m, london, rmb)

    shape = (4, 3, len(occ), len(occ))
    ov = np.empty(shape, dtype=complex)
    ham = np.empty_like(ov)
    dhci = np.empty_like(ham[0])
    dsci = np.empty_like(ov[0])
    steps = (step, -step, .5*step, -.5*step)
    error = 0.
    for i, left in enumerate(occ):
        for j, right in enumerate(occ):
            a, b, v, da, db, dv = ref._project(left, right, s, h, g, ds, dh, dg)
            expected = state.hamiltonian[i, j]-e0*state.overlap[i, j]
            dhci[:, i, j], dsci[:, i, j] = _direction(a, b, v, da, db, dv, e0-sys.nuclear)
            error = max(error, abs(expected-ref._expand(a, b, v, e0-sys.nuclear)))
            for idx, dt in enumerate(steps):
                for k in range(3):
                    overlap = a+dt*da[k]
                    ov[idx, k, i, j] = la.det(overlap)
                    ham[idx, k, i, j] = ref._expand(overlap, b+dt*db[k], v+dt*dv[k], e0-sys.nuclear)
    out = np.array([[_roots(state.coefficients, x, y)
                     for x, y in zip(xs, ys, strict=True)]
                    for xs, ys in zip(ov, ham, strict=True)])
    wide = (out[0]-out[1])/step
    narrow = (out[2]-out[3])/(.5*step)
    c = state.coefficients
    e = state.energies-e0
    z = 2.*(c.conj().T@dhci@c)-(e[:, None]+e[None, :])*(c.conj().T@dsci@c)
    return z, float(error), maximum(wide-narrow), maximum(z-(4*narrow-wide)/3.)


def check(label='h3', *, gauge='london', balance='rmb', light_speed=12.,
          exact=False, gpu=False, step=.002):
    state = sp.solve(ref.system(label), light_speed=light_speed, gpu=gpu)
    if exact:
        y = spinor_noci.full(state)
    else:
        y = ci.solve(state, rotations=[[0., np.pi/2., 0.], [-np.pi/2., 0., 0.]])
    opts = dict(gauge=gauge, balance=balance, origin=None if gauge == 'london' else (.31, .03, -.17))
    t = time.perf_counter()
    z = y.zeeman(**opts)
    seconds = time.perf_counter()-t
    value, error, change, finite = reference(y, step=step, **opts)
    mask = np.arange(y.rank)//2
    delta = value-z
    return dict(label=label, gauge=gauge, balance=balance, gpu=gpu, exact=exact,
                generators=len(y.generators), rank=y.rank, seconds=seconds,
                energy=error, field_change=change, finite=finite,
                ground=maximum(delta[:, :2, :2]),
                interpair=maximum(np.where(mask[:, None] == mask[None, :], 0., delta)),
                maximum=maximum(delta))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', choices=('h3', 'p', 'li', 'b'), default='h3')
    p.add_argument('--gauge', choices=('london', 'common'), default='london')
    p.add_argument('--balance', choices=('rmb', 'rkb'), default='rmb')
    p.add_argument('--light-speed', type=float, default=12.)
    p.add_argument('--step', type=float, default=.002)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--exact', action='store_true')
    print(json.dumps(check(**vars(p.parse_args()))))


if __name__ == '__main__':
    main()
