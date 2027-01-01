"""Check MP2 spatial Raman by geometry shifts and independent potential energies."""
import argparse
import json

import numpy as np
from scipy import linalg, optimize

from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as mr

from .mp2_density_motion import _weights, population, potential
from .mp2_density_motion_orca import FIELD, contract
from .mp2_vcd import solve
from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum


def _stationary(mol):
    """Polish the small validation SCFs by a direct occupied-virtual root."""
    mf = solve(mol)
    n = mol.nelectron//2
    c = mf.mo_coeff

    def rotate(x):
        u = np.zeros_like(c)
        u[n:, :n] = x.reshape(-1, n)
        z = c @ linalg.expm(u-u.T)
        d = 2*z[:, :n] @ z[:, :n].T
        f = z.T @ (mf.get_hcore()+mf.get_veff(mol, d)) @ z
        return z, f

    root = optimize.root(lambda x: rotate(x)[1][n:, :n].ravel(), np.zeros(n*(mol.nao-n)))
    z, f = rotate(root.x)
    if not maximum(f[n:, :n]) < 5.e-14:
        raise ArithmeticError('insufficiently converged validation reference')
    eo, co = linalg.eigh(f[:n, :n])
    ev, cv = linalg.eigh(f[n:, n:])
    mf.mo_coeff = z @ linalg.block_diag(co, cv)
    mf.mo_energy = np.r_[eo, ev]
    return mf


def check(label='water', frozen=0, gpu=False, step=.0005, corr=False):
    mol = molecule(label)
    xyz = mol.atom_coords()
    v = np.random.default_rng(714).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    mf = _stationary(mol)
    fractions = np.array([-.12, .23, .5, .9, 1.27])
    opts = dict(frozen=frozen, correlation_only=corr, order=2)
    r = mr.kernel(mf.to_gpu() if gpu else mf, fractions, v, bond=(0, 1), fractional=True, **opts)

    def displaced(t):
        p = xyz+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        axis = p[1]-p[0]
        q = md.electric(_stationary(m), fractions*np.linalg.norm(axis), axis=axis, origin=p[0], **opts)
        return tuple(getattr(profile, key) for profile in [q.first, q.second]
                     for key in ('charge', 'density', 'first_moment'))

    fd = _diff(displaced, step)
    row = dict(label=label, frozen=frozen, gpu=gpu, correlation_only=corr, step=step)
    for i, name in enumerate(('first', 'second')):
        p = getattr(r, name)
        row[name] = {key: maximum(getattr(p.derivative, key)[0]-fd[3*i+j])
                     for j, key in enumerate(('charge', 'density', 'first_moment'))}
        row[name]['trace'] = maximum(p.derivative.electrons)
    return row


def energy(label='water', frozen=0, gpu=False, motion_step=.003, field_step=.004,
           probe_step=.006):
    """A three-parameter calculation using only reconverged PySCF energies."""
    mol = molecule(label)
    xyz = mol.atom_coords()
    v = np.random.default_rng(41).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    mf = solve(mol)
    fraction = .43
    seed = mf.make_rdm1()
    table = []
    for k in (-2, -1, 1, 2):
        m = mol.set_geom_(xyz+k*motion_step*v, unit='Bohr', inplace=False)
        op = potential(m, fraction)
        table.append([population(m, op, seed, frozen, j*field_step*FIELD, probe_step)
                      for j in range(-3, 4)])
    sums = np.tensordot([1., -8., 8., -1.], np.array(table), axes=1)/(12*motion_step)
    device = mf.to_gpu() if gpu else mf
    row = dict(label=label, frozen=frozen, gpu=gpu, field_step=field_step, motion_step=motion_step,
               probe_step=probe_step, energies=int(np.size(table)//2*6))
    for corr, tag in [(False, 'total'), (True, 'correlation')]:
        result = mr.kernel(device, [fraction], v, bond=(0, 1), fractional=True, frozen=frozen,
                           correlation_only=corr, order=2)
        values = sums @ [0. if corr else 1., 1.]
        row[tag] = {}
        for degree, name in enumerate(('first', 'second'), start=1):
            p = getattr(result, name).derivative.charge[0]
            analytic = contract(p, degree)[0]
            fd = (_weights(3, degree) @ (values-values[3]))/field_step**degree
            row[tag][name] = dict(analytic=float(analytic), energies=float(fd),
                                  error=float(abs(analytic-fd)))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', nargs='?', default='water')
    parser.add_argument('--frozen', type=int, default=0)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--correlation-only', action='store_true')
    parser.add_argument('--energy', action='store_true')
    parser.add_argument('--field-step', type=float, default=.004)
    args = parser.parse_args()
    if args.energy:
        if args.correlation_only:
            parser.error('--energy always checks both densities')
        stats = energy(args.label, args.frozen, args.gpu, field_step=args.field_step)
    else:
        stats = check(args.label, args.frozen, args.gpu, corr=args.correlation_only)
    print(json.dumps(stats, allow_nan=False))
