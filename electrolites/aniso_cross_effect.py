"""Static continuous-wave DNP with two electron doublets and one shared nucleus.

Cyclic MHz, kelvin, tesla, microseconds. See docs/M3_ANISO_CROSS_EFFECT.md
for the electron-secular projection and the two bath choices.
"""
from dataclasses import dataclass

import numpy as np

from . import aniso, aniso_dnp as dnp, aniso_hyperfine_epr as hf
from .aniso_endor import MUB_MHZ_T, _axis, _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import MU_N_MHZ_T
from .aniso_radical_pair import Pair, Radical
from .aniso_zeem import _blocks

__all__ = ['CrossEffect', 'Polarization', 'matching']


@dataclass(frozen=True)
class Polarization:
    """Two electron spin fractions, one nuclear fraction, and drive-off values."""
    electrons: np.ndarray
    nuclear: np.ndarray
    off: np.ndarray

    @property
    def enhancement(self):
        if abs(self.off[2]) < 1.e-12:
            raise ValueError('nuclear reference too small to normalize')
        return self.nuclear/self.off[2]


_S = aniso._spin(.5)
_SPINS = np.array([[aniso._embed(x, [i], [2]*3) for x in _S] for i in range(3)])
_UP = np.repeat([2, 1, 1, 0], 2)


def matching(nuclear_mhz, transverse_mhz, pseudosecular_mhz):
    """Return the minimizing electron detuning magnitude and inner gap.

    Valid only for axial J = (d,d,Jzz) and hyperfine a Sz Ix on
    electron 1, no other hyperfine terms. transverse_mhz is d, and
    pseudosecular_mhz is a. See the exact spectrum in the method note.
    """
    n = abs(_scalar(nuclear_mhz, 'nuclear frequency'))
    d = abs(_scalar(transverse_mhz, 'transverse electron coupling'))
    a = abs(_scalar(pseudosecular_mhz, 'pseudosecular hyperfine'))
    q = np.hypot(n, a/2)
    if not n:
        raise ValueError('supply a nonzero nuclear frequency')
    if n*d >= q*q:
        return 0., float(np.hypot(d-n, a/2))
    return float(np.sqrt(q*q-(n*d/q)**2)), float(a*d/(2*q))


def _frame(axis):
    """Descending Zeeman basis, common phases for coupling and drive."""
    return np.linalg.eigh(np.einsum('a,aij->ij', axis, _S))[1][:, ::-1]


def _local(baths, target, u):
    identity = np.eye(8)
    result = np.zeros((64, 64), complex)
    for s, bath, p in zip(_SPINS, baths, target, strict=True):
        x, y, z = u.conj().T @ s @ u
        for op, rate in ((x+1j*y, (1+p)/(2*bath.t1_us)),
                         (x-1j*y, (1-p)/(2*bath.t1_us)),
                         (z, 2/bath.t2_us-1/bath.t1_us)):
            loss = op.conj().T @ op
            result += rate*(np.kron(op, op.conj())-.5*np.kron(loss, identity)
                            -.5*np.kron(identity, loss.T))
    return result


def _stationary_zero_order(e, orders, bath):
    """Stationary drive-off density for the local baths, generally non-Gibbs."""
    mask = orders[:, None] == orders
    keep = np.flatnonzero(mask)
    freq = (e[:, None]-e[None, :])[mask]
    trace = np.eye(len(e))[mask]
    a = bath[np.ix_(keep, keep)]-2j*np.pi*np.diag(freq)
    rhs = -a @ (trace/len(e))
    a[-1], rhs[-1] = trace, 0.
    change = np.zeros(mask.shape, complex)
    change[mask] = np.linalg.solve(a, rhs)
    if np.max(abs(change-change.conj().T)) > 1.e-8:
        raise ArithmeticError('ill-conditioned local-bath reference')
    return .5*(change+change.conj().T)


class CrossEffect(dnp._Rotating):
    """Electron-secular three-spin system with a full single-quantum drive.

    Supply two Radical objects, one with a single spin-half nucleus and
    one with none. remote_mhz couples the other electron to that nucleus.
    coupling_mhz multiplies +S1.J.S2. separation_nm adds the point dipole.
    Use baths in electron 1, electron 2, nucleus order. Local relaxation
    uses independent Zeeman jumps. Eigenstate relaxation resolves all
    static Bohr frequencies. Only local baths accept explicit spin targets.
    """

    def __init__(self, left, right, field_t, temperature_k, baths, *,
                 coupling_mhz=0., separation_nm=None, remote_mhz=0.,
                 microwave_axis=(1., 0., 0.), relaxation='local', targets=None):
        if not isinstance(left, Radical) or not isinstance(right, Radical):
            raise TypeError('supply two radicals')
        sites = (*left.nuclei, *right.nuclei)
        if len(sites) != 1 or sites[0].spin != .5 or not _scalar(sites[0].g_n, 'g_n'):
            raise ValueError('select exactly one magnetic spin-half nucleus')
        baths = tuple(baths)
        if len(baths) != 3 or not all(isinstance(x, dnp.Bath) for x in baths):
            raise ValueError('supply two electron baths and one nuclear bath')
        if relaxation not in ('local', 'eigenstate') or (targets is not None and relaxation != 'local'):
            raise ValueError('choose local or eigenstate relaxation, targets require local')
        b = aniso._field(aniso._real_grid(field_t))
        mw = _axis(microwave_axis)
        kt = _scalar(temperature_k, 'temperature', positive=True)*aniso.KB_CM*hf.MHZ_PER_CM
        g = np.array([hf._tensor(r.g, 'g') for r in (left, right)])
        axes = np.array([_axis(b @ g[0]), _axis(b @ g[1]), _axis(b)])
        frames = [_frame(x) for x in axes]
        lab = np.kron(np.kron(*frames[:2]), frames[2])
        pair = Pair(left, right, coupling_mhz=coupling_mhz, separation_nm=separation_nm)
        self.coupling_mhz = pair.coupling_mhz
        self.electron_mhz = MUB_MHZ_T*np.linalg.norm(b @ g, axis=1)
        self.nuclear_mhz = MU_N_MHZ_T*sites[0].g_n*np.linalg.norm(b)
        # Use the same tensor conventions as the radical pair. Add the
        # coupling of the second electron to the same physical nucleus.
        h = pair._h+np.einsum('a,aij->ij', b, pair._b)
        remote = _SPINS[1 if left.nuclei else 0]
        h += np.einsum('ab,aij,bjk->ik', hf._tensor(remote_mhz, 'remote A'), remote, _SPINS[2])
        h = lab.conj().T @ h @ lab
        change = abs(_UP[:, None]-_UP)
        self.discarded_mhz = float(np.linalg.norm(np.where(change, h, 0.), 2))
        h[change != 0] = 0.
        e, u = np.linalg.eigh(h)
        e -= e[0]
        tol = 512*np.finfo(float).eps*max(1., e[-1])
        for block in _blocks(e, tol):
            e[block] = e[block].mean()
        self.energies_mhz = e
        self.inner_gap_mhz = float(e[4]-e[3])
        self._orders = _UP[::-1]
        gap = min(e[2]-e[1], e[6]-e[5])
        width = max(e[1], e[5]-e[2], e[-1]-e[6])
        if (gap <= max(tol, width) or self.discarded_mhz > .05*gap
                or np.linalg.norm(u[_UP[:, None] != self._orders]) > 1.e-8):
            raise ValueError('need three well-separated electronic sectors in the high-field limit')
        self.gap_mhz = gap
        self._max_gap = max(e[5], e[-1]-e[2])
        drive = MUB_MHZ_T*np.einsum('a,sab,sbij->ij', mw, g, _SPINS[:2])
        self._drive_norm = float(np.linalg.norm(drive, 2))
        drive = lab.conj().T @ drive @ lab
        drive[change != 1] = 0.
        if np.linalg.norm(drive) <= 1.e-12*self._drive_norm:
            raise ValueError('no transverse electronic drive')
        self.drive_mhz_t = u.conj().T @ drive @ u
        self._obs = 2*u.conj().T @ _SPINS[:, 2] @ u
        self._obs[:, self._orders[:, None] != self._orders] = 0.
        if relaxation == 'local':
            bare = np.r_[self.electron_mhz, -self.nuclear_mhz]
            p = -np.tanh(bare/(2*kt)) if targets is None else _real(targets, 'targets')
            if p.shape != (3,) or np.any(abs(p) > 1.):
                raise ValueError('supply three target spin fractions in [-1, 1]')
            self.dissipator_us = _local(baths, p, u)
            product = np.array([1.])
            for value in p:
                product = np.kron(product, [.5*(1+value), .5*(1-value)])
            # If the target product commutes with H it is an exact
            # stationary state. Keep a zero reference exactly small.
            if not np.any(h*(product[:, None]-product)):
                self._centered = u.conj().T @ np.diag(product-.125) @ u
            else:
                self._centered = _stationary_zero_order(e, self._orders, self.dissipator_us)
        else:
            self.dissipator_us, self.min_bohr_spacing_mhz = dnp._dissipator(
                e, kt, u.conj().T @ _SPINS @ u, np.tile([0., 0., 1.], (3, 1)), baths, tol)
            w = np.expm1(-e/kt)
            self._centered = np.diag((w-w.mean())/np.exp(-e/kt).sum())
        self._off_density = np.eye(8)/8+self._centered
        if np.linalg.eigvalsh(self._off_density).min() < -1.e-8:
            raise ArithmeticError('nonpositive drive-off state')
        self._reference = np.einsum('sij,ji->s', self._obs, self._centered).real

    def _pack(self, values):
        return Polarization(values[:, :2], values[:, 2], self._reference.copy())
