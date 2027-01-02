"""Finite-wavevector current of a scalar semilocal pseudopotential."""
from numbers import Integral

import numpy as np
from pyscf import gto
from pyscf.dft.LebedevGrid import LEBEDEV_NGRID, MakeAngularGrid
from scipy.special import eval_legendre


def validate_grid(grid):
    if (not isinstance(grid, (tuple, list)) or len(grid) != 2
            or any(not isinstance(x, Integral) or isinstance(x, bool) for x in grid)
            or grid[0] < 2 or grid[1] < 6 or grid[1] not in LEBEDEV_NGRID):
        raise ValueError('ecp_grid must specify radial and Lebedev point counts')


def _radial(mol, site, count):
    """Radial measure including r², one row per nonlocal projector."""
    table = mol._ecpbas
    rows = table[(table[:, gto.ATOM_OF] == site) & (table[:, gto.ANG_OF] >= 0)]
    primitives = []
    for row in rows:
        n = row[gto.NPRIM_OF]
        i, j = row[gto.PTR_EXP], row[gto.PTR_COEFF]
        primitives.append((row[gto.ANG_OF], row[gto.RADI_POWER],
                           mol._env[i:i+n], mol._env[j:j+n]))
    alpha = min(a.min() for _, _, a, _ in primitives)
    if not np.isfinite(alpha) or alpha <= 0.:
        raise ValueError('expected positive finite scalar ECP exponents')
    radius = np.sqrt(54./alpha)
    x, w = np.polynomial.legendre.leggauss(count)
    r = (x+1)*(.5*radius)
    channels = {}
    for ell, power, exponents, coeff in primitives:
        value = (np.exp(-np.outer(r*r, exponents)) @ coeff)*r**power
        channels[ell] = channels.get(ell, 0.)+(.5*radius*w)*value
    return r, channels


def _degree(x):
    """Taylor remainder bound on the finite interval of integration."""
    if x > 8.:
        raise NotImplementedError('photon wavevector times ECP quadrature radius exceeds eight')
    error = x*x/2
    for p in range(2, 64):
        error *= x/(p+1)
        if error < 1.e-14:
            return p
    raise RuntimeError('ECP plane-wave series failed to converge')


def _project(mol, center, density, xp, grid, r, channels, scale, degree, straight):
    """Eliminate the radial coordinate before integrating propagation directions."""
    u = grid[:, :3]
    ao = mol.eval_gto('GTOval', (center+r[:, None, None]*u).reshape(-1, 3))
    ao = xp.asarray(ao.reshape(len(r), len(u), -1))
    ao *= xp.asarray(4*np.pi*grid[:, 3])[None, :, None]
    cosine = u @ u.T
    angular = xp.asarray(np.stack([(2*ell+1)/(4*np.pi)*eval_legendre(ell, cosine)
                                   for ell in channels])).reshape(len(channels), -1)
    radial = xp.asarray(np.stack(list(channels.values()), axis=1))
    weights = xp.asarray(r[None, :]*scale[None, :]**np.arange(3, degree+1)[:, None])
    # D_ab-D_ba accounts for reversing the line segment. Both endpoint
    # AOs are evaluated at the same radius about the projector center.
    delta = density-density.T
    g = len(u)
    size = g*g if straight else g
    total = xp.zeros((degree-2, size), dtype=density.dtype)
    step = max(1, (16 << 20)//(8*g*g))
    for first in range(0, len(r), step):
        sl = slice(first, first+step)
        batch = ao[sl]
        t = (batch @ delta) @ batch.swapaxes(1, 2)
        t = t.reshape(len(batch), -1)*(radial[sl] @ angular)
        if not straight:
            t = t.reshape(len(batch), g, g).sum(axis=2)
        total += weights[:, sl] @ t
    return total


def remainder(mol, site, density, xp, directions, k, path, *, nrad=64, nang=302):
    """Numerically integrate orders three to convergence in site coordinates."""
    # Reject oversized quadratures before constructing dense angular
    # kernels or diagonalizing the Legendre recurrence for radial nodes.
    if 32.e-6*(nang**2+nrad**2) > mol.max_memory:
        raise MemoryError('ECP plane-wave quadrature exceeds max_memory')
    r, channels = _radial(mol, site, nrad)
    degree = _degree(k*r[-1])
    result = xp.zeros((len(directions), 3), dtype=xp.complex128)
    if degree < 3:
        return result
    straight = path == 'straight'
    width = min(96, len(directions))
    estimate = (nang*nang*(2*len(channels)+3+degree*straight)
                + 3*nang*nrad*mol.nao + 4*(degree+1)*nang*width)
    if 8.e-6*estimate > mol.max_memory:
        raise MemoryError('ECP plane-wave quadrature exceeds max_memory')
    grid = MakeAngularGrid(nang)
    u = xp.asarray(grid[:, :3])
    angular = _project(mol, mol.atom_coord(site), density, xp, grid, r, channels,
                       k*r, degree, straight)
    # On the straight line y -> x the phase of order p integrates to
    # sum_j (n.x)^(p-j) (n.y)^j / (p+1). On either radial leg only
    # the term with j=0 survives after using the antisymmetric density.
    for start in range(0, len(directions), 96):
        sl = slice(start, start+96)
        dot = directions[sl] @ u.T
        powers = xp.empty((degree+1, *dot.shape))
        powers[0] = 1.
        for p in range(1, degree+1):
            powers[p] = powers[p-1]*dot
        factor = -1./6
        for p, block in enumerate(angular, start=3):
            factor *= -1j/(p+1)
            if straight:
                y = powers[:p+1].reshape(-1, len(u)) @ block.reshape(len(u), len(u)).T
                line = (powers[p::-1]*y.reshape(p+1, *dot.shape)).sum(axis=0)
            else:
                line = powers[p]*block
            result[sl] += factor*(line @ u)
    return result


class Current:
    """Contract exact site moments as they are built, then add the finite-k tail."""

    def __init__(self, mol, path, contract, xp, grid=None):
        self.grid = (64, 302) if grid is None else tuple(grid)
        self.mol, self.path, self.contract, self.xp = mol, path, contract, xp
        self.terms = []

    def record(self, site, v, a, b):
        def reduced(t):
            n = self.mol.nao
            return self.xp.asarray(self.contract(t.reshape(-1, n, n), True)).reshape(-1, *t.shape[:-2])

        self.terms.append((site, reduced(v), reduced(a), reduced(b)))

    def amplitude(self, index, directions, k, density):
        xp = self.xp
        unit = xp.asarray(directions)
        j = xp.zeros(unit.shape, dtype=xp.complex128)
        n = self.mol.nao
        for site, v, a, b in self.terms:
            value = v[index]-1j*k*(unit @ a[index])
            value -= .5*k*k*xp.einsum('di,dj,ijv->dv', unit, unit, b[index])
            value += remainder(self.mol, site, density.reshape(n, n), xp, unit, k, self.path,
                               nrad=self.grid[0], nang=self.grid[1])
            shift = unit @ xp.asarray(self.mol.atom_coord(site))
            j += xp.exp(-1j*k*shift)[:, None]*value
        # GTO_ft_pxp = i k x FT(gradient), with the phase exp(-i k.r).
        return 1j*k*xp.cross(unit, j).T
