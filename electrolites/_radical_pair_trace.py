"""Sparse quantum propagation of an isotropic singlet-born radical pair.

The normalized random-phase nuclear state gives an unbiased trace
estimate. See docs/M3_ANISO_RADICAL_PAIR.md for the polynomial bound.
"""
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy import sparse
from scipy.special import jv

from . import aniso_hyperfine_epr as hf
from .aniso_endor import MUB_MHZ_T, _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import MU_N_MHZ_T, _integer


@dataclass(frozen=True)
class Trace:
    """Each row is one nuclear realization, columns are requested times."""
    times_us: np.ndarray
    singlet: np.ndarray
    triplet: np.ndarray
    matvecs_per_sample: int

    @property
    def survival(self):
        return self.singlet+self.triplet


def _iso(value, name):
    a = hf._tensor(value, name)
    if np.max(abs(a-np.eye(3)*a[0, 0])) > 1.e-12:
        raise ValueError(f'{name} must be isotropic')
    return a[0, 0]


def _sparse_pair(left, right, coupling, ks, kt, maximum):
    """Complex symmetric off-diagonals in angular units, plus real diagonals."""
    g = [_iso(r.g, 'g') for r in (left, right)]
    nuclei = [(i, site) for i, r in enumerate((left, right)) for site in r.nuclei]
    dims = [hf._dimension(n.spin) for _, n in nuclei]
    z = prod(dims)
    if 4*z > maximum:
        raise ValueError(f'need {4*z} states, exceeds max_states')
    k = np.arange(z, dtype=np.int32)
    # Electron order ++, +-, -+, -- with the nuclear index running fastest.
    diag = np.zeros((4, z))
    zeeman = np.zeros_like(diag)
    row, col, data = [k+z], [k+2*z], [np.full(z, np.pi*coupling-1j*(kt-ks)/4)]
    radius = np.zeros_like(diag)
    radius[1:3] = np.pi*abs(coupling)
    for i in range(4):
        a, b = .5-i//2, .5-i%2
        diag[i] += coupling*a*b
        zeeman[i] += MUB_MHZ_T*(g[0]*a+g[1]*b)
    for index, (side, site) in enumerate(nuclei):
        if site.q_mhz is not None:
            raise ValueError('the sparse isotropic model excludes quadrupoles')
        a = _iso(site.a_mhz, 'A')
        stride = prod(dims[index+1:])
        digit = (k//stride) % dims[index]
        m = site.spin-digit
        zeeman -= MU_N_MHZ_T*_scalar(site.g_n, 'g_n')*m
        flip = 2-side
        idx = k[digit > 0]
        x = m[idx]
        plus = np.pi*a*np.sqrt((site.spin-x)*(site.spin+x+1))
        for block in range(4):
            if block & flip:
                diag[block] -= .5*a*m
                continue
            diag[block] += .5*a*m
            # Simultaneously lower the electron and raise this nucleus.
            row.append(block*z+idx)
            col.append((block+flip)*z+idx-stride)
            data.append(plus)
            radius[block, idx] += abs(plus)
            radius[block+flip, idx-stride] += abs(plus)
    upper = sparse.csr_matrix((np.concatenate(data), (np.concatenate(row), np.concatenate(col))),
                              shape=(4*z, 4*z))
    del row, col, data
    return upper+upper.T, diag*2*np.pi, zeeman*2*np.pi, radius


def _series(dt, radius, loss, spread, tol):
    """Bessel series inside a Bernstein ellipse containing the numerical range."""
    scale = 1.25*radius+3*spread
    if not scale:
        return 1., np.array([np.exp(-loss*dt)])
    eta = np.arcsinh(spread/scale/np.sqrt(1-(radius/scale)**2))
    # Majorize the tail via the Bessel generating function on |w|=exp(eta+u).
    u = np.geomspace(.03, 5., 81)
    m = (np.log(2*(1+np.sqrt(2))/tol/(-np.expm1(-u)))
         + dt*(scale*np.sinh(eta+u)-loss))/u
    count = max(1, int(np.ceil(m.min())))
    k = np.arange(count)
    c = 2*np.exp(-loss*dt)*(-1j)**(k % 4)*jv(k, scale*dt)
    c[0] *= .5
    return scale, c


class QuantumTrace:
    """All nuclear spins retained, stochastic trace or a specified nuclear ket.

    Isotropic spin-half electronic radicals, singlet preparation and a
    field along z. Hyperfine and +J S1.S2 coefficients are in cyclic MHz.
    Exchange, rates and nuclear sites stay fixed when sweeping the field.
    """

    def __init__(self, left, right, *, coupling_mhz=0., ks_per_us, kt_per_us,
                 backend='cpu', max_states=2**21):
        ks, kt = (_scalar(k, 'rate', nonnegative=True) for k in (ks_per_us, kt_per_us))
        if backend not in ('cpu', 'gpu'):
            raise ValueError('backend must be cpu or gpu')
        matrix, diag, zeeman, radius = _sparse_pair(
            left, right, _iso(coupling_mhz, 'J'), ks, kt, _integer(max_states, 'max_states'))
        self._xp = np
        if backend == 'gpu':
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix
            self._xp = cp
            matrix = csr_matrix(matrix)
        self._matrix = matrix
        self._diag, self._zeeman, self._radius = diag, zeeman, radius
        self._loss, self._spread = (ks+kt)/4, abs(ks-kt)/4
        self._delta = (ks-kt)/4
        self.dimension = matrix.shape[0]

    def _step(self, ket, diag, scale, coeff):
        x = ket
        out = coeff[0]*x
        if len(coeff) > 1:
            y = (self._matrix @ x+diag*x)/scale
            out += coeff[1]*y
            for c in coeff[2:]:
                x, y = y, (2/scale)*(self._matrix @ y+diag*y)-x
                out += c*y
        return out

    def propagate(self, field_t, times_us, *, samples=1, seed=0,
                  nuclear_ket=None, tolerance=1.e-11):
        """Return transient singlet and triplet samples for nonnegative times.

        Reuse the seed for correlated field differences. A supplied,
        unit-normalized nuclear_ket replaces stochastic sampling.
        The tolerance covers polynomial truncation in exact arithmetic.
        """
        xp = self._xp
        b = _scalar(field_t, 'z field')
        times = np.atleast_1d(_real(times_us, 'times'))
        if times.ndim != 1 or min(times) < 0.:
            raise ValueError('supply nonnegative times in a vector')
        tol = _scalar(tolerance, 'tolerance', positive=True)
        if not 1.e-15 <= tol < 1.:
            raise ValueError('use tolerance in [1e-15,1)')
        samples = _integer(samples, 'samples')
        rng = np.random.default_rng(_integer(seed, 'seed', 0))
        z = self.dimension//4
        if nuclear_ket is not None:
            state = np.asarray(nuclear_ket)
            if (samples != 1 or state.shape != (z,) or state.dtype.kind not in 'iufc'
                    or not np.isfinite(state).all() or abs(np.linalg.norm(state)-1.) > 1.e-10):
                raise ValueError('give one normalized nuclear ket')
        h = self._diag+b*self._zeeman
        lo = (h-self._radius).min()
        hi = (h+self._radius).max()
        # Remove a real scalar energy (global phase) and the mean loss.
        diag = (h-.5*(lo+hi)).astype(complex)
        diag[[0, 3]] += 1j*self._delta
        diag = xp.asarray(diag.ravel())
        radius = .5*(hi-lo)
        grid, inverse = np.unique(times, return_inverse=True)
        dt = np.diff(np.r_[0., grid])
        # Limit polynomial growth for complex energies and split long intervals.
        steps = np.maximum(1, np.ceil(dt*max(self._spread/4., radius/400.)).astype(int))
        step_tol = tol/steps.sum()
        plans = [_series(t/n, radius, self._loss, self._spread, step_tol)
                 for t, n in zip(dt, steps, strict=True)]
        out = np.empty((2, samples, len(grid)))
        for sample in range(samples):
            if nuclear_ket is None:
                state = np.exp(2j*np.pi*rng.random(z))/np.sqrt(z)
            ket = xp.zeros((4, z), complex)
            ket[1] = xp.asarray(state)/np.sqrt(2.)
            ket[2] = -ket[1]
            ket = ket.ravel()
            for i, ((scale, c), n) in enumerate(zip(plans, steps, strict=True)):
                for _ in range(n):
                    ket = self._step(ket, diag, scale, c)
                a, b, d, f = ket.reshape(4, z)
                out[0, sample, i] = float(xp.sum(abs(b-d)**2))*.5
                out[1, sample, i] = float(xp.sum(abs(a)**2+abs(f)**2+.5*abs(b+d)**2))
        count = sum((len(c)-1)*n for (_, c), n in zip(plans, steps, strict=True))
        return Trace(times, out[0][:, inverse], out[1][:, inverse], int(count))
