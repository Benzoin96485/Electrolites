"""Moving electronic moments checked by independent quadrature at displaced geometries."""
import argparse
import json

import numpy as np

from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as mp2

from .mp2_spatial_raman import _stationary
from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum

EDGES = np.array([-.37, .12, .56, .88, 1.4])


def check(label='HeH', *, frozen=0, step=.001, order=40, panels=128):
    """Integrate -s*rho on independent Gauss nodes with the incident field along the bond."""
    if order < 1 or panels < 4 or panels % 4 or not 0. < step < np.inf:
        raise ValueError('need a positive step and order and panels divisible by four')
    mol = molecule(label)
    xyz = mol.atom_coords()
    v = np.random.default_rng(631).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    x, weights = np.polynomial.legendre.leggauss(order)
    low, width = EDGES[:-1, None], np.diff(EDGES)[:, None]
    fractions = low+.5*width*(1+x)
    opts = dict(frozen=frozen, order=2)

    def displaced(t):
        p = xyz+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        bond = p[1]-p[0]
        length = np.linalg.norm(bond)
        e = bond/length
        s = fractions*length
        q = md.electric(_stationary(m), s.ravel(), axis=e, origin=p[0], **opts)
        values = []
        for rank, line in enumerate((q.first, q.second), 1):
            rho = line.density
            for _ in range(rank):
                rho = np.tensordot(e, rho, axes=1)
            values.append(-.5*length*width[:, 0]*((s*rho.reshape(s.shape)) @ weights))
        return values

    reference = displaced(0.)
    target = _diff(displaced, step)
    result = dict(label=label, frozen=frozen, step=step, order=order, errors={})
    grid = np.r_[(low+width*np.arange(panels)/panels).ravel(), EDGES[-1]]
    mf = _stationary(mol)
    for stride in (4, 2, 1):
        p = mp2.kernel(mf, grid[::stride], v, **opts, bond=(0, 1), fractional=True)
        errors = {}
        for j, (key, line) in enumerate((('raman', p.first), ('hyper', p.second))):
            a = line.polarize().slabs(np.arange(1, len(EDGES)-1)*(panels//stride))
            value = target[j]
            share = value*value.sum()
            errors[key] = dict(moment=maximum(a.reference-reference[j]),
                               amplitude=maximum(a.amplitude[0]-value),
                               shares=maximum(a.shares[0]-share))
            if stride == 1:
                result[key] = dict(amplitude=a.amplitude[0].tolist(), signed=a.shares[0].tolist(),
                                   strength=float(a.strength[0]), residual=float(a.defect[0]))
        result['errors'][panels//stride] = errors
    return result


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('label', nargs='?', default='HeH')
    arg.add_argument('--frozen', type=int, default=0)
    arg.add_argument('--step', type=float, default=.001)
    arg.add_argument('--order', type=int, default=40)
    arg.add_argument('--panels', type=int, default=128)
    print(json.dumps(check(**vars(arg.parse_args())), allow_nan=False))
