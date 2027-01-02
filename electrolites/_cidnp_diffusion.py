"""Isotropic low-field CIDNP of an exchanging, flexible biradical.

See docs/M3_ANISO_CIDNP.md for geometry, normalization, noise, and
the independent comparison to the FAD data of Zhukov et al.
"""
from dataclasses import dataclass
from math import comb

import numpy as np

from . import aniso
from .aniso_endor import MUB_MHZ_T, _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer


# |S>, |T+>, |T0>, |T-> times the observed spin 1/2. Keep only
# density elements conserving the total magnetic quantum number.
_ROOT = np.sqrt(.5)
_ELECTRONS = np.array([[0., 1., 0., 0.], [_ROOT, 0., _ROOT, 0.],
                       [-_ROOT, 0., _ROOT, 0.], [0., 0., 0., 1.]])
_FRAME = np.kron(_ELECTRONS, np.eye(2))
_PS = np.repeat([1., 0., 0., 0.], 2)
_M = np.repeat([0., 1., 0., -1.], 2)
_IZ = np.tile([.5, -.5], 4)
_TOTAL = _M+_IZ
_I, _J = np.where(_TOTAL[:, None] == _TOTAL)
_TRACE = (_I == _J).astype(float)
_UNIT = np.eye(8)
_SPIN = np.array([[_FRAME.T @ aniso._embed(x, [i], [2]*3) @ _FRAME
                   for x in aniso._spin(.5)] for i in range(3)])


def _sandwich(a, b):
    return a[_I[:, None], _I]*b[_J, _J[:, None]]


def _commutator(h):
    return 2j*np.pi*(_sandwich(h, _UNIT)-_sandwich(_UNIT, h))


def _noise(ops, mask):
    # Positive damping operator [A, Q rho - rho Q^dagger]. The spectral
    # multiplier of the masked transitions is supplied later at each r,B.
    damping = 0.
    for a in ops:
        q = a*mask
        loss = a @ q
        damping += (_sandwich(loss, _UNIT)+_sandwich(_UNIT, loss.conj().T)
                    -_sandwich(q, a)-_sandwich(a, q.conj().T))
    return damping


def _spectral_blocks():
    a, b, _ = _SPIN
    # Rotational average of S1.(1-3rr).S2. Use the symmetric traceless
    # Cartesian components, including both real and imaginary flip terms.
    xx, yy, zz = (x @ y for x, y in zip(a, b, strict=True))
    dipole = [np.sqrt(.2)*(2*zz-xx-yy), np.sqrt(.6)*(xx-yy)]
    for j, k in ((0, 1), (0, 2), (1, 2)):
        dipole.append(np.sqrt(.6)*(a[j] @ b[k]+a[k] @ b[j]))
    field = np.vstack([a, b])
    dm = _M[:, None]-_M
    ds = _PS[:, None]-_PS
    local = [_noise(field, (ds == 0) & (abs(dm) == k)) for k in (0, 1)]
    for k in (-1, 0, 1):
        local.append(_noise(field, (ds != 0) & (dm == k*ds)))
    return np.array(local), np.array([_noise(dipole, abs(dm) == k) for k in range(3)])


@dataclass(frozen=True)
class Contact:
    """Per initial pair. Spin is the signed nuclear fraction times the yield."""
    singlet_yield: np.ndarray
    spin: np.ndarray
    escape_yield: np.ndarray

    @property
    def polarization(self):
        if np.min(self.singlet_yield) < 1.e-12:
            raise ValueError('contact yield too small to condition on')
        return self.spin/self.singlet_yield


class FlexibleBiradical:
    """Equal-weight radial cells, decreasing distances, last cell reactive.

    One isotropic hyperfine coupling to spin 1/2 on electron 1. Spectators
    are static, independent spin-halves with only longitudinal couplings.
    Exchange multiplies +S1.S2, including its sign. Frequencies are cyclic
    MHz. Noise variance uses angular units per us squared. The point
    dipolar constant is the positive coefficient of the traceless tensor.
    """

    def __init__(self, radial_nm, exchange_mhz, diffusion_nm2_us, *,
                 g, hyperfine_mhz, nuclear_mhz_t, contact_per_us, escape_per_us,
                 spectator_count=0, spectator_mhz=0., spectator_side=1,
                 variance_per_us2=0., local_tau_us=0., rotation_tau_us=0.,
                 noise_mhz_t=None, dipole_mhz_nm3=52.04):
        r = _real(radial_nm, 'radial distances')
        j = _real(exchange_mhz, 'exchange')
        gs = _real(g, 'electronic g factors')
        if (r.ndim != 1 or not len(r) or min(r) <= 0. or np.any(np.diff(r) >= 0.)
                or j.shape != r.shape or gs.shape != (2,) or min(gs) <= 0.):
            raise ValueError('supply descending radial sites, one J per site and two positive g factors')
        diffusion = _scalar(diffusion_nm2_us, 'diffusion', nonnegative=True)
        self.distances_nm = r.copy()
        self.exchange_mhz = j.copy()
        self._hop = np.r_[0., diffusion/np.diff(r)**2, 0.]
        self.contact_per_us = _scalar(contact_per_us, 'contact', positive=True)
        self.escape_per_us = _scalar(escape_per_us, 'escape', positive=True)
        self._local_tau = _scalar(local_tau_us, 'local time', nonnegative=True)
        self._rot_tau = _scalar(rotation_tau_us, 'rotation time', nonnegative=True)
        self._var = _scalar(variance_per_us2, 'angular variance', nonnegative=True)
        if self._var and self._local_tau == 0.:
            raise ValueError('nonzero variance requires a positive correlation time')
        self._dd = (2*np.pi*_scalar(dipole_mhz_nm3, 'dipole', nonnegative=True))**2
        self._omega = (MUB_MHZ_T*gs.mean() if noise_mhz_t is None else
                       _scalar(noise_mhz_t, 'noise frequency', positive=True))
        a = _scalar(hyperfine_mhz, 'hyperfine')
        gamma = _scalar(nuclear_mhz_t, 'nuclear frequency')
        n = _integer(spectator_count, 'spectator count', 0)
        if _integer(spectator_side, 'spectator side', 0) > 1 or n > 128:
            raise ValueError('supply a spectator side 0 or 1 and at most 128 spectators')
        self._shifts = _scalar(spectator_mhz, 'spectator')*(np.arange(n+1)-n/2)
        self._weights = np.array([comb(n, k)/2**n for k in range(n+1)])
        left, right, nucleus = _SPIN
        self._zeeman = _commutator(MUB_MHZ_T*(gs[0]*left[2]+gs[1]*right[2])-gamma*nucleus[2])
        self._base = _commutator(a*np.sum(left @ nucleus, axis=0))+self.escape_per_us*np.eye(20)
        self._exchange = _commutator(-np.diag(_PS))
        self._contact = .5*self.contact_per_us*np.diag(_PS[_I]+_PS[_J])
        self._offset = _commutator(_SPIN[spectator_side, 2])
        self._field, self._dipole = _spectral_blocks()

    def _solve(self, fields, shifts, xp, invert):
        b = xp.asarray(fields)
        hf = xp.asarray(shifts)
        w = self._omega*b
        eye = xp.eye(20)
        trace = xp.asarray(_TRACE)
        mat = (xp.asarray(self._base)+b[:, None, None]*xp.asarray(self._zeeman)
               +hf[:, None, None]*xp.asarray(self._offset))
        jop = xp.asarray(self._exchange)
        local, dipole = xp.asarray(self._field), xp.asarray(self._dipole)
        tau = self._rot_tau
        if tau:
            spectrum = self._dd*tau/(1+(2*np.pi*tau*w[:, None]*xp.arange(3))**2)
            orient = (spectrum @ dipole.reshape(3, -1)).reshape(-1, 20, 20)
        tau = self._local_tau
        noise = 2*self._var*tau
        if noise:
            mat += noise*(local[0]+local[1]/(1.+(2*np.pi*tau*w[:, None, None])**2))
        # Block Thomas elimination from the reflecting end towards the
        # contact. Carry the integrated trace through the same elimination.
        green = None
        total = trace
        for k, (r, j) in enumerate(zip(self.distances_nm, self.exchange_mhz, strict=True)):
            prev, nxt = self._hop[k:k+2]
            site = mat+j*jop+(prev+nxt)*eye
            if self._rot_tau:
                site += orient/r**6
            if noise:
                freq = j-w[:, None]*xp.arange(-1, 2)
                weights = noise/(1.+(2*np.pi*tau*freq)**2)
                site += (weights @ local[2:].reshape(3, -1)).reshape(-1, 20, 20)
            if green is not None:
                site -= prev**2*green
                total = trace+prev*xp.sum(total[..., None]*green, axis=-2)
            if k == len(self.distances_nm)-1:
                site += xp.asarray(self._contact)
            green = invert(site)
        source = xp.asarray(_TRACE*(1.-_PS[_I])/6)
        density = green @ source
        reactive = xp.asarray(self.contact_per_us*_TRACE*_PS[_I])
        weighted = reactive*xp.asarray(2*_IZ[_I])
        out = xp.stack((density @ reactive, density @ weighted,
                        self.escape_per_us*xp.sum(total*density, axis=1)), axis=1)
        return out if xp is np else xp.asnumpy(out)

    def profile(self, field_t, *, backend='cpu', batch_size=128):
        """Integrate a spin-unpolarized triplet born at contact in each field."""
        b = np.atleast_1d(_real(field_t, 'field'))
        if b.ndim != 1 or not len(b):
            raise ValueError('supply a field or nonempty field vector')
        size = _integer(batch_size, 'batch size')
        if backend == 'cpu':
            xp = np
            invert = np.linalg.inv
        elif backend == 'gpu':
            import cupy as xp
            import cupyx

            def invert(a):
                with cupyx.errstate(linalg='raise'):
                    return xp.linalg.inv(a)
        else:
            raise ValueError('choose cpu or gpu backend')
        fields = np.repeat(b, len(self._shifts))
        shifts = np.tile(self._shifts, len(b))
        values = np.empty((len(fields), 3), complex)
        for k in range(0, len(fields), size):
            sl = slice(k, k+size)
            values[sl] = self._solve(fields[sl], shifts[sl], xp, invert)
        if (not np.isfinite(values).all() or np.max(abs(values.imag)) > 1.e-7
                or np.max(abs(values[:, 0]+values[:, 2]-1.)) > 1.e-6
                or np.min(values[:, 2].real) < -1.e-7
                or np.min(values[:, 0].real-abs(values[:, 1].real)) < -1.e-7):
            raise ArithmeticError('unphysical contact yield or ill-conditioned radial solve')
        signals = np.einsum('nsj,s->jn', values.real.reshape(len(b), -1, 3), self._weights)
        return Contact(*signals)
