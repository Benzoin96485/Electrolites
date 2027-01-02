"""Periodic magnetic dipoles in three-dimensional crystals.

Cartesian tensors with a cell-translation Fourier phase. Energies in
cm^-1, fields in T, moments in mu_B, lengths in angstrom. See
docs/M3_ANISO_DIPOLAR_LATTICE.md for shape and Bloch conventions.
"""
from dataclasses import dataclass
from math import prod

import numpy as np
from pyscf.data import nist
from scipy.linalg import block_diag
from scipy.optimize import brentq
from scipy.special import erfc

from . import aniso
from .aniso_weiss import Weiss, _real, _sqrt, _temperature
from .qdpt import _thermal_response

DIPOLAR_CM_A3 = aniso.DIPOLAR*nist.BOHR**3
GAMMA = (0., 0., 0.)


def _positive(x, name):
    a = _real(x, name)
    if a.ndim or a <= 0.:
        raise ValueError(f'give a positive {name}')
    return float(a)


def _boundary(demagnetization):
    if isinstance(demagnetization, str):
        if demagnetization == 'sphere':
            return np.eye(3)/3.
        if demagnetization == 'periodic':
            return np.zeros((3, 3))
        raise ValueError('use sphere, periodic or a demagnetization tensor')
    n = _real(demagnetization, 'demagnetization tensor')
    if n.shape == (3,):
        n = np.diag(n)
    if (n.shape != (3, 3) or np.max(abs(n-n.T)) > 1.e-12 or abs(np.trace(n)-1.) > 1.e-12
            or np.linalg.eigvalsh(n)[0] < -1.e-12):
        raise ValueError('demagnetization tensor must be symmetric positive semidefinite with trace 1')
    return .5*(n+n.T)


def _grid(basis, radius, limit):
    """Include every integer vector inside the sphere for shifts up to 1/2."""
    extents = radius*np.linalg.norm(np.linalg.inv(basis), axis=1)
    if not np.isfinite(extents).all():
        raise ValueError('invalid Ewald grid range')
    bounds = [int(np.ceil(x+.5)) for x in extents]
    if prod(2*n+1 for n in bounds) > limit:
        raise ValueError('grid exceeds max_points, check cell or splitting parameter')
    axes = [np.arange(-n, n+1, dtype=float) for n in bounds]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)


def _real_tensor(r, eta):
    """Negative Hessian of erfc(eta r)/r, excluding self."""
    dist = np.linalg.norm(r, axis=1)
    s = eta*dist
    e = (2/np.sqrt(np.pi))*s*np.exp(-s*s)
    b = (erfc(s)+e)/dist**3
    c = (3*b+2*s*s*e/dist**3)/dist**2
    return b[:, None, None]*np.eye(3)-np.einsum('i,ia,ib->iab', c, r, r)


def _qpoint(q):
    q = _real(q, 'wavevector in reciprocal lattice units')
    if q.shape != (3,):
        raise ValueError('give three reciprocal coordinates')
    return q-np.rint(q)


@dataclass(frozen=True)
class Uniform:
    """Energy per cell and dipolar field at each site for repeated moments."""
    energy_cm: float
    field_t: np.ndarray


@dataclass(frozen=True)
class Instability:
    """Highest eigenvalue and orthonormal physical moment modes at one q."""
    temperature: float
    q_rlu: np.ndarray
    largest_eigenvalue: float
    moment_modes: np.ndarray

    @property
    def projector(self):
        m = self.moment_modes.reshape(len(self.moment_modes), 3*self.moment_modes.shape[1])
        return m.T @ m.conj()


class DipolarLattice:
    """Point dipoles on fractional site rows in an aniso.CrystalCell.

    For wavefunction response give one complete local SpinOrbitModel
    per site or use from_centers. Geometric tensors and uniform energies
    are also available without local models.
    """

    def __init__(self, cell, fractional, *, models=None, demagnetization='sphere',
                 eta_inv_angstrom=None, cutoff=6., max_points=1000000):
        if not isinstance(cell, aniso.CrystalCell):
            raise TypeError('supply a CrystalCell')
        self.cell = cell
        pos = _real(fractional, 'fractional positions')
        if pos.ndim != 2 or pos.shape[1] != 3 or not len(pos):
            raise ValueError('give one row of three fractional coordinates per site')
        self.fractional = pos
        self.nsites = n = len(pos)
        self.models = None if models is None else tuple(models)
        if self.models is not None:
            if len(self.models) != n or any(not isinstance(m, aniso.SpinOrbitModel)
                                            for m in self.models):
                raise ValueError('supply one spin-orbit model per site')
            if any(len(m.parts) != 1 or m.parts[0][0] != 1 for m in self.models):
                raise ValueError('choose local manifolds without thermodynamic corrections')
        self.demagnetization = _boundary(demagnetization)
        if eta_inv_angstrom is None:
            eta_inv_angstrom = np.sqrt(np.pi)/np.cbrt(cell.volume_angstrom3)
        self.eta_inv_angstrom = eta = _positive(eta_inv_angstrom, 'splitting parameter')
        self.cutoff = cut = _positive(cutoff, 'cutoff')
        if not isinstance(max_points, (int, np.integer)) or isinstance(max_points, bool) or max_points < 1:
            raise ValueError('max_points must be a positive integer')
        direct = cell.matrix_angstrom
        for j in range(1, n):
            diff = pos[:j]-pos[j]
            r = (diff-np.rint(diff)) @ direct.T
            if np.min(np.linalg.norm(r, axis=1)) < 1.e-6*nist.BOHR:
                raise ValueError('sites must be distinct modulo lattice translations')
        self._reciprocal = 2*np.pi*np.linalg.inv(direct).T
        self._real_indices = _grid(direct, cut/eta, max_points)
        self._recip_indices = _grid(self._reciprocal, 2*eta*cut, max_points)

    @classmethod
    def from_centers(cls, cell, centers, **options):
        """Use the position (bohr) and truncated moment of each POLY center."""
        centers = tuple(centers)
        if not centers or not all(isinstance(c, aniso.Center) for c in centers):
            raise ValueError('supply magnetic centers')
        if any(len(c.model.parts) != 1 or c.model.parts[0][0] != 1 for c in centers):
            raise ValueError('choose local manifolds without thermodynamic corrections')
        xyz = np.array([aniso._position(c.position) for c in centers])
        pos = cell.fractional(xyz.T*nist.BOHR).T
        models = [c.model.truncated(c.nstates) for c in centers]
        return cls(cell, pos, models=models, **options)

    def tensor(self, q_rlu=GAMMA):
        """Energy tensor D_ij(q) in inverse angstrom cubed, shape (n,n,3,3).

        m_j(R) = m_j exp(+2 pi i q.R), R integer cell indices.
        The site phases are not absorbed into the Bloch amplitudes.
        """
        q = _qpoint(q_rlu)
        eta = self.eta_inv_angstrom
        volume = self.cell.volume_angstrom3
        k = (self._recip_indices-q) @ self._reciprocal.T
        k2 = np.einsum('ga,ga->g', k, k)
        if np.any(q) and np.any(k2 < np.finfo(float).tiny):
            raise ValueError('wavevector too small to resolve its direction')
        use = (k2 > 0.) & (k2 <= (2*eta*self.cutoff)**2)
        k, k2 = k[use], k2[use]
        coeff = (4*np.pi/volume)*np.exp(-k2/(4*eta**2))/k2
        recip = np.einsum('g,ga,gb->gab', coeff, k, k)
        n = self.nsites
        out = np.empty((n, n, 3, 3), complex)
        basis = self.cell.matrix_angstrom
        rows = self._real_indices
        phase = np.exp(2j*np.pi*(rows @ q))
        for i in range(n):
            for j in range(i, n):
                if i == j and i:
                    out[i, i] = out[0, 0]
                    continue
                delta = self.fractional[j]-self.fractional[i]
                shift = np.rint(delta)
                offset = basis @ (delta-shift)
                r = rows @ basis.T+offset
                r2 = np.einsum('na,na->n', r, r)
                use = (r2 > 0.) & (r2 <= (self.cutoff/eta)**2)
                real = _real_tensor(r[use], eta)
                block = np.einsum('n,nab->ab', phase[use], real)
                block += np.einsum('g,gab->ab', np.exp(1j*(k @ offset)), recip)
                if i == j:
                    block -= (4*eta**3/(3*np.sqrt(np.pi)))*np.eye(3)
                    block = block.real
                else:
                    block *= np.exp(-2j*np.pi*np.dot(q, shift))
                out[i, j] = block
                out[j, i] = block.conj().T
        if not np.any(q):
            out = out.real+(4*np.pi/volume)*self.demagnetization
        return out

    def couplings_cm(self, q_rlu=GAMMA):
        """Blocks in cm^-1 for +m_i.D_ij.m_j, physical moments in mu_B."""
        return self.tensor(q_rlu)*DIPOLAR_CM_A3

    def uniform(self, moments_mu_b):
        """Evaluate a real cell-periodic moment pattern."""
        m = _real(moments_mu_b, 'magnetic moments')
        if self.nsites == 1 and m.shape == (3,):
            m = m[None]
        if m.shape != (self.nsites, 3):
            raise ValueError('give one moment vector per site')
        grad = np.einsum('ijab,jb->ia', self.couplings_cm(), m)
        return Uniform(.5*float(np.sum(m*grad)), -grad/aniso.MUB_CM)

    def _local_models(self):
        if self.models is None:
            raise ValueError('supply local models for magnetic response')
        return self.models

    def weiss(self):
        """Cell-periodic nonlinear mean field. The order parameter is moment in mu_B."""
        return Weiss(self._local_models(), -self.couplings_cm(), operator='moment')

    def _instability(self, t, q, kernel):
        roots = []
        for m in self._local_models():
            _, _, _, mean, r = _thermal_response(
                np.diag(m.energies_cm), m.moment, aniso.KB_CM*t)
            if np.max(abs(mean)) > 1.e-8:
                raise ValueError('zero moment is not stationary')
            roots.append(_sqrt(r))
        d = block_diag(*roots)
        j = -kernel.transpose(0, 2, 1, 3).reshape(d.shape)
        w, v = np.linalg.eigh(d @ j @ d)
        leading = np.isclose(w, w[-1], rtol=1.e-9, atol=1.e-11)
        u, sigma, _ = np.linalg.svd(d @ v[:, leading], full_matrices=False)
        modes = u[:, sigma > sigma[0]*1.e-10].T.reshape(-1, self.nsites, 3)
        return Instability(t, q, float(w[-1]), modes)

    def instability(self, temperature, q_rlu=GAMMA):
        """Linear feedback at a specified wavevector and zero average moment."""
        q = _qpoint(q_rlu)
        return self._instability(_temperature(temperature), q, self.couplings_cm(q))

    def critical_temperature(self, low, high, q_rlu=GAMMA):
        """Find a continuous instability at fixed q in a supplied temperature bracket."""
        a, b = _temperature(low), _temperature(high)
        if a >= b:
            raise ValueError('give ascending temperature limits')
        q = _qpoint(q_rlu)
        kernel = self.couplings_cm(q)
        t = brentq(lambda x: self._instability(x, q, kernel).largest_eigenvalue-1., a, b)
        return self._instability(t, q, kernel)
