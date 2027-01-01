"""Displaced RKB TDHF and a one-electron spectral control in a transported doublet."""
import argparse
import json

import numpy as np
from scipy import linalg

from electrolites import spinor_displacement as sd
from electrolites import spinor_response as sr
from electrolites import spinor_spatial_raman as spatial
from electrolites import x2c_spinor as sp
from electrolites._population import host

from .spinor_displacement import integrate
from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum

CUTS = np.array([-.4, .14, .5, .73, 1.2])
LIGHT = np.array([.3+.12j, -.4j, .15-.27j])


def options(speed, gpu):
    return dict(gpu=gpu, light_speed=speed, field=(.001, -.002, .003),
                origin=(.1, -.3, .2), conv_tol=1.e-13, conv_tol_grad=6.e-12)


def _direction(mol):
    v = np.random.default_rng(7).normal(size=(mol.natm, 3))
    return v/np.linalg.norm(v)


def _spectrum(ref, state, z):
    """One electron, no SCF kernel. Project onto the moving Kramers pair."""
    sys = state._system
    if sys.nelec != 1:
        raise ValueError('one-electron control required')
    u0, u = host(ref._system.ao), host(sys.ao)
    inv = np.linalg.inv(u0)
    p0 = inv @ host(ref.rkb_density) @ inv.T
    # The polar factor agrees at first order with the symmetric metric
    # connection. Exclude a free rotation within the degenerate pair.
    rotation, _ = linalg.polar(linalg.solve(u, u0))
    e, c = linalg.eigh(host(sys.h))
    i = sys.m
    if abs(e[i]-e[i+1]) > 1.e-10 or e[i+2]-e[i] < 1.e-5:
        raise ArithmeticError('expected one isolated positive-energy doublet')
    pair = c[:, i:i+2]
    projector = pair @ pair.conj().T
    d = projector @ rotation @ p0 @ rotation.T @ projector
    d /= np.trace(d)
    # Both negative and positive branches contribute to a complete
    # one-electron resolvent. The excluded pair is dark to r.
    mask = np.ones(len(e), dtype=bool)
    mask[i:i+2] = False
    v = c[:, mask]
    delta = e[mask]-np.mean(e[i:i+2])
    r = host(sr._electric(sys, sys.origin))
    left = (v/(delta-z)) @ v.conj().T
    right = (v/(delta+z)) @ v.conj().T
    response = -(left @ r @ d+d @ r @ right)
    alpha = -np.einsum('aij,bji->ab', r, response)
    return u @ response @ u.T, alpha


def check(label='water', gpu=False, frequency=.06, damping=.005, speed=12., step=.0026,
          quadrature=0):
    """Compare with a four-point nuclear difference, with distances in bohr."""
    if not 0. < step < np.inf:
        raise ValueError('need a positive finite step')
    mol = molecule(label)
    if quadrature < 0 or (quadrature and mol.cart):
        raise ValueError('direct quadrature needs a positive order and spherical AOs')
    xyz = mol.atom_coords()
    v = _direction(mol)
    kw = options(speed, gpu)
    state = sp.solve(mol, **kw)
    seed = host(state.density)
    opts = dict(frequency=frequency, damping=damping)
    response = spatial.density(state, v, **opts)
    mode = response.project(CUTS, bond=(0, 1), fractional=True, polarization=LIGHT)
    stats = dict(label=label, gpu=gpu, frequency=frequency, damping=damping, speed=speed, step=step,
                 residual=response.residual, defect=maximum(mode.defect),
                 trace=maximum(mode.total.derivative.electrons),
                 idempotency=response.idempotency_error, nullity=response.nullity)
    if mol.nelectron == 1:
        y, alpha = _spectrum(state, state, response.frequency)
        stats.update(spectrum=maximum(y-host(response.rkb_density)),
                     alpha=maximum(alpha-response.alpha))
    else:
        lagrangian = state.raman(**opts, translation=False)
        stats['lagrangian'] = maximum(response.alpha_derivative[0]
                                      -np.einsum('axij,ax->ij', lagrangian.polarizability, v))

    def displaced(t):
        p = xyz+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        s = sp.solve(m, dm0=seed, **kw)
        if mol.nelectron == 1:
            raw, alpha = _spectrum(state, s, response.frequency)
        else:
            r = s.response(**opts, density=True)
            raw, alpha = host(r.rkb_density), host(r.alpha)
        n = p[1]-p[0]
        length = np.linalg.norm(n)
        y = np.einsum('a,aij->ij', LIGHT, raw)
        profiles = sd.project(s, CUTS*length, axis=n, origin=p[0], rkb_density=y)
        result = (raw, alpha, (n/length) @ alpha @ LIGHT, profiles.large.charge,
                  profiles.small.charge, profiles.total.density, profiles.small.electrons)
        if quadrature:
            # Integrate the two spinor amplitudes directly in real space,
            # without analytic plane operators or an auxiliary momentum basis.
            u = np.vstack(m.sph2spinor_coeff())
            w = linalg.block_diag(u, u)
            ll, ss = integrate(m, (w.conj().T @ y @ w)[None], CUTS*length, n/length,
                               p[0], quadrature)
            result += (ll[0], ss[0])
        return result

    d, da, projected, large, small, rho, pop, *direct = _diff(displaced, step)
    if quadrature:
        stats.update(order=quadrature, plane_large=maximum(mode.large.derivative.density[0]-direct[0]),
                     plane_small=maximum(mode.small.derivative.density[0]-direct[1]))
    stats.update(matrix=maximum(host(response.derivative[0])-d),
                 polar=maximum(response.alpha_derivative[0]-da),
                 projected=maximum(mode.alpha_derivative[0]-projected),
                 large=maximum(mode.large.derivative.charge[0]-large),
                 small=maximum(mode.small.derivative.charge[0]-small),
                 density=maximum(mode.total.derivative.density[0]-rho),
                 population=maximum(mode.small.derivative.electrons[0]-pop))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', nargs='?', default='water')
    parser.add_argument('--frequency', type=float, default=.06)
    parser.add_argument('--damping', type=float, default=.005)
    parser.add_argument('--quadrature', type=int, default=0)
    parser.add_argument('--step', type=float, default=.0026)
    parser.add_argument('--physical', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.label, args.gpu, args.frequency, args.damping,
                           speed=None if args.physical else 12., step=args.step,
                           quadrature=args.quadrature), allow_nan=False))
