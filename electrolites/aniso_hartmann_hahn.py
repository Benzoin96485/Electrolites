"""Electron–nuclear exchange during a spin lock with repeated electron resets.

One optically addressed triplet and one quantum nucleus. Frequencies in
MHz, times in µs, fields in T. See docs/M3_ANISO_HARTMANN_HAHN.md.
"""
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from . import aniso_hyperfine_epr as hf
from ._odmr_lindblad import Triplet, _triplet
from ._population import host
from .aniso_dd_sensing import _grid
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import _integer
from .aniso_odmr import ODMR
from .aniso_optical_polarization import NuclearState, _eigenvectors
from .aniso_pulsed_odmr import PulsedODMR, _Carrier, _gate
from .aniso_spin_lock import _evolve
from .aniso_zulf import _adjoint, _axis


@dataclass(frozen=True)
class Crossing:
    """First-order matching frequency and full avoided-crossing gap in MHz."""
    lower: int
    upper: int
    frequency_mhz: float
    gap_mhz: float


@dataclass(frozen=True)
class OpticalReset:
    """Finite optical evolution before an ideal electronic reset.

    Count photons during the gate, then retain the nuclear marginal of
    all three optical manifolds after the complete laser and dark intervals.
    """
    model: ODMR
    pump_per_us: float
    gate_us: tuple[float, float]
    laser_us: float
    dark_us: float

    def _operators(self, basis, n):
        rate = _scalar(self.pump_per_us, 'pump', positive=True)
        laser = _scalar(self.laser_us, 'laser duration', positive=True)
        dark = _scalar(self.dark_us, 'dark duration', nonnegative=True)
        model = self.model
        gate = _gate(model, rate, self.gate_us)
        if laser < self.gate_us[1]:
            raise ValueError('optical gate extends beyond the laser pulse')
        cycle = expm(model._dark*dark) @ expm((model._dark+rate*model._pump)*laser)
        g, e, shelf = model._blocks
        bright = basis[:, :n]
        maps, prepared = [], []
        for v in (bright, basis[:, n:2*n], basis[:, 2*n:]):
            out = cycle[:, g] @ np.kron(v, v.conj())
            trace = np.zeros((n*n, n*n), complex)
            for sl in (g, e):
                a = out[sl].reshape(3, n, 3, n, n*n)
                trace += np.trace(a, axis1=0, axis2=2).reshape(n*n, n*n)
            maps.append(trace+out[shelf])
            p = (bright @ _adjoint(bright)).T.ravel() @ out[g]
            prepared.append(p.reshape(n, n).T)
        maps = np.stack(maps)
        ident = np.eye(n).ravel()
        if np.max(abs(ident @ maps-ident)) > 1.e-8:
            raise ArithmeticError('optical nuclear map lost trace')
        return gate, maps, np.stack(prepared)


@dataclass(frozen=True)
class Transfer:
    """Last word of shots after the requested number of complete words.

    bright and photons have axes (scan, shot within word). The nuclear
    state includes the reset following the final shot. The unconditional
    map includes no selection on an optical measurement outcome.
    """
    bright: np.ndarray
    spectator: np.ndarray | None
    photons: np.ndarray | None
    reset_bright: np.ndarray | None
    before: NuclearState
    after: NuclearState


def _density(a, n):
    if a is None:
        return np.eye(n)/n
    a = np.asarray(a)
    if (a.shape != (n, n) or a.dtype.kind not in 'ifcu' or not np.isfinite(a).all()
            or np.max(abs(a-_adjoint(a))) > 1.e-10 or abs(np.trace(a)-1.) > 1.e-10
            or np.linalg.eigvalsh(a).min() < -1.e-10):
        raise ValueError('expected a normalized positive nuclear density')
    return .5*(a+_adjoint(a))


def _repeat(channel, density, count, xp):
    # Project accumulated roundoff back to trace preservation. A tiny
    # drift of the unit eigenvalue would be amplified by long powers.
    n = int(density.shape[-2]**.5)
    trace = xp.eye(n).reshape(1, n*n)
    power = channel
    while count.max():
        power = power+trace.T @ (trace-trace @ power)/n
        density = xp.where(xp.asarray(count % 2)[:, None, None], power @ density, density)
        count //= 2
        if count.max():
            power = power @ power
    return density


def _select(h, n, optical_axis, branch):
    # Remove the nuclear degrees of freedom to label the three electronic
    # levels. Their conditional nuclear blocks retain the hyperfine tensor.
    bare = np.trace(h.reshape(3, n, 3, n), axis1=1, axis2=3)/n
    e, v = np.linalg.eigh(bare)
    if min(np.diff(e)) < 1.e-10*max(1., np.ptp(e)):
        raise ValueError('resolve degenerate electronic levels before selecting a branch')
    ordered = _eigenvectors(1., optical_axis)
    weights = abs(_adjoint(ordered) @ v)**2
    _, index = linear_sum_assignment(-weights)
    order = index[[1, 1-branch, 1+branch]]
    overlap = weights[[1, 1-branch, 1+branch], order]
    if min(overlap) <= .5:
        raise ValueError('electronic branch labels are ambiguous along this optical axis')
    return e[order], np.kron(v[:, order], np.eye(n)), overlap


class HartmannHahn:
    """Spin-lock transfer to a single nucleus with an isolated electronic line.

    The electronic branch connected to m_s=0 is prepared before each shot.
    Select branch ±1 by overlap with spin projections along optical_axis.
    An optional pulsed ODMR gate supplies diagonal readout blocks. The
    optional OpticalReset also transfers the nuclear state through the
    finite optical cycle before reinitializing the electron.
    """
    def __init__(self, ground: Triplet, field_t, *, branch=-1, optical_axis=(0., 0., 1.),
                 nuclear_axis=None, polarization=(1., 0., 0.),
                 readout: PulsedODMR | OpticalReset | None = None):
        if len(ground.nuclei) != 1:
            raise ValueError('supply exactly one nucleus')
        if isinstance(branch, bool) or not isinstance(branch, (int, np.integer)) or abs(branch) != 1:
            raise ValueError('select electronic branch +1 or -1')
        field = _real(field_t, 'field')
        if field.shape != (3,):
            raise ValueError('supply a Cartesian field in tesla')
        self.axis = _axis(field if nuclear_axis is None else nuclear_axis)
        n = hf._dimension(ground.nuclei[0].spin)
        if n > 8:
            raise ValueError('dense reset channels support nuclear spin up to 7/2')
        self._n = n
        reference, drive, _ = _triplet(ground, field, n, [n])
        e, basis, overlap = _select(reference, n, _axis(optical_axis), int(branch))
        self.branch_overlap = overlap
        self.carrier_mhz = abs(e[1]-e[0])
        self.branch_sign = int(np.sign(e[1]-e[0]))
        self.spectator_detuning_mhz = min(abs(abs(e[2]-e[i])-self.carrier_mhz)
                                           for i in (0, 1))
        d = np.einsum('k,kij->ij', _axis(polarization), drive)
        transition = (_adjoint(basis) @ d @ basis)[0, n]
        self.rabi_mhz_t = abs(transition)
        if self.rabi_mhz_t < 1.e-10:
            raise ValueError('forbidden microwave transition along this polarization')
        # Fix the relative phase so a cosine field couples as positive X.
        basis[:, n:2*n] *= np.exp(-1j*np.angle(transition))
        self._static = _adjoint(basis) @ reference @ basis
        self._drive = (_adjoint(basis) @ d @ basis)/self.rabi_mhz_t
        h = self._static.reshape(3, n, 3, n)
        self._h0, self._h1 = [h[k, :, k, :]-e[k]*np.eye(n) for k in range(2)]
        self.omitted_ratio = max(np.linalg.norm(h[i, :, j, :], 2)/abs(e[j]-e[i])
                                 for i, j in [(0, 1), (0, 2), (1, 2)])
        self._gate = None
        self._optical = None
        self._prepared = None
        if readout is not None:
            finite = isinstance(readout, OpticalReset)
            h_readout = readout.model._ground_mhz if finite else readout.h_mhz
            if (h_readout.shape != reference.shape
                    or not np.allclose(h_readout, reference, atol=1.e-8, rtol=1.e-12)):
                raise ValueError('readout must use the same ground Hamiltonian')
            if finite:
                gate, self._optical, self._prepared = readout._operators(basis, n)
            else:
                gate = readout.gate
            g = (_adjoint(basis) @ gate @ basis).reshape(3, n, 3, n)
            self._gate = np.stack([g[a, :, a, :] for a in range(3)])

    def crossings(self):
        """All nuclear pairs of the mean block, before coupling to other pairs."""
        e, v = np.linalg.eigh(.5*(self._h0+self._h1))
        if np.min(np.diff(e)) <= 1.e-10*max(1., np.ptp(e)):
            raise ValueError('degenerate mean nuclear levels need full propagation')
        # The off-diagonal dressed block is (H0-H1)/2. The gap is twice
        # the absolute matrix element, including for spin greater than 1/2.
        coupling = _adjoint(v) @ (self._h0-self._h1) @ v
        return [Crossing(i, j, float(e[j]-e[i]), float(abs(coupling[i, j])))
                for i in range(self._n) for j in range(i+1, self._n)]

    def _lab(self, t, r, delta, label, pulse, steps):
        """Lab-frame pulse operators. Use one carrier table per distinct setting."""
        n, s = self._n, self.branch_sign
        carrier = self.carrier_mhz-s*delta
        length = 0. if pulse is None else (.25 if label == '+' else .75)/pulse
        if min(carrier) <= 0. or max(carrier*(t+2*length)) > 1.e8:
            raise ValueError('need positive carrier and at most 1e8 lab cycles')
        settings, inverse = np.unique(np.column_stack([carrier, r]), return_inverse=True, axis=0)
        result = np.empty((len(t), 3*n, n), complex)
        for index, (frequency, rate) in enumerate(settings):
            selected = inverse.ravel() == index
            duration = frequency*t[selected]
            offset = frequency*length
            start = np.full_like(duration, offset)
            hold = _Carrier(self._static, rate*self._drive, frequency, steps)
            u = hold.pulse(start, duration, np)
            if pulse is None:
                # Demodulate the selected branch before the ideal analyzer.
                u[:, n:2*n] *= np.exp(2j*np.pi*s*duration)[:, None, None]
                a, b = np.sqrt(.5), np.sqrt(.5)*(1 if label == '+' else -1)
                rot = np.kron([[a, -b, 0.], [b, a, 0.], [0., 0., 1.]], np.eye(n))
                u = rot @ u @ rot
            else:
                # Both Y pulses run on the same clock as the X lock.
                y = _Carrier(self._static, pulse*self._drive, frequency, steps)
                phase = np.full_like(duration, -.25*s)
                first = y.pulse(phase, start, np)
                last = y.pulse(phase+offset+duration, start, np)
                u = last @ u @ first
            result[selected] = u[:, :, :n]
        # Suppress linear accumulation of roundoff in long reset sequences.
        left, values, right = np.linalg.svd(result, full_matrices=False)
        if np.max(abs(values-1.)) > 1.e-6:
            raise ArithmeticError('lab propagator lost unitarity')
        return (left @ right).reshape(len(t), 3, n, n)

    def run(self, duration_us, rabi_mhz, *, sequence='+', cycles=1, initial=None,
            detuning_mhz=0., pulse_mhz=None, wait_us=0., retention=1.,
            backend='cpu', batch_size=256, lab_steps=None):
        """Broadcast lock time, Rabi setting, detuning and complete word count.

        Each + or - prepares an upper or lower dressed electron, respectively.
        The signed detuning is added to the selected branch's diagonal.
        Optional rectangular Y pulses have angles pi/2 (+) or 3pi/2 (-)
        at the specified Rabi rate. Otherwise rotations are instantaneous.
        After each shot trace out the electron, wait in the bright state
        and mix toward a completely unpolarized nucleus by 1-retention.
        Set lab_steps to the number of quadrature steps per carrier period
        to keep all three electronic levels and both microwave sidebands.
        """
        if not isinstance(sequence, str) or not sequence or set(sequence)-set('+-'):
            raise ValueError('supply a nonempty sequence of + and - shots')
        count = np.atleast_1d(cycles)
        if (not count.size or count.ndim != 1 or count.dtype.kind not in 'iu'
                or count.min() < 1 or count.max() > 2**40):
            raise ValueError('expected positive integral word counts up to 2**40')
        t, r, delta, count = np.broadcast_arrays(
            _grid(duration_us, 'lock time'), _grid(rabi_mhz, 'Rabi rate'),
            _grid(detuning_mhz, 'detuning', signed=True), count)
        pulse = None if pulse_mhz is None else _scalar(pulse_mhz, 'pulse Rabi rate', positive=True)
        wait = _scalar(wait_us, 'wait', nonnegative=True)
        keep = _scalar(retention, 'nuclear retention', nonnegative=True)
        if keep > 1.:
            raise ValueError('retention must be in [0,1]')
        if max(t*(r+abs(delta)+np.linalg.norm(self._h0)+np.linalg.norm(self._h1))) > 1.e9:
            raise ValueError('too many lock cycles for accurate phases')
        n = self._n
        if lab_steps is not None:
            lab_steps = _integer(lab_steps, 'steps per period', minimum=8)
        levels = 2 if lab_steps is None else 3
        start = _density(initial, n)
        chunk = min(_integer(batch_size, 'batch size'), max(1, 2**18//n**4))
        if backend == 'gpu':
            import cupy as xp
            import cupyx
            guard = cupyx.errstate(linalg='raise')
        elif backend == 'cpu':
            xp = np
            guard = nullcontext()
        else:
            raise ValueError('select cpu or gpu')
        bright = np.empty((len(t), len(sequence)))
        spectator = None if levels == 2 else np.empty_like(bright)
        photons = None if self._gate is None else np.empty_like(bright)
        prepared = None if self._prepared is None else np.empty_like(bright)
        before, after = np.empty((2, len(t), n, n), complex)
        with guard:
            unit = xp.eye(n)
            idle = _evolve(xp.asarray(self._h0), wait, xp)
            mixed = xp.outer(unit.ravel(), unit.ravel())/n
            reset = keep*xp.kron(idle, idle.conj())+(1.-keep)*mixed
            x = xp.kron(xp.asarray([[0., 1.], [1., 0.]]), unit)
            y = xp.kron(xp.asarray([[0., -1j], [1j, 0.]]), unit)
            branch = xp.kron(xp.diag(xp.asarray([0., 1.])), unit)
            base = xp.zeros((2*n, 2*n), complex)
            base[:n, :n], base[n:, n:] = xp.asarray(self._h0), xp.asarray(self._h1)
            for i in range(0, len(t), chunk):
                sl = slice(i, i+chunk)
                b = len(t[sl])
                if lab_steps is None:
                    static = base+xp.asarray(delta[sl])[:, None, None]*branch
                    lock = static+.5*xp.asarray(r[sl])[:, None, None]*x
                    u = _evolve(lock, xp.asarray(t[sl])[:, None], xp)
                maps = {}
                for label in set(sequence):
                    if lab_steps is not None:
                        k = xp.asarray(self._lab(t[sl], r[sl], delta[sl], label, pulse, lab_steps))
                    else:
                        sign = 1 if label == '+' else -1
                        if pulse is None:
                            rot = (xp.eye(2*n)-1j*sign*y)/np.sqrt(2.)
                        else:
                            length = (.25 if sign == 1 else .75)/pulse
                            rot = _evolve(static+.5*pulse*y, length, xp)
                        k = (rot @ u @ rot)[..., :n].reshape(b, levels, n, n)
                    if self._optical is None:
                        channel = xp.einsum('baik,bajl->bijkl', k, k.conj()).reshape(b, n*n, n*n)
                    else:
                        parts = xp.einsum('baik,bajl->baijkl', k, k.conj()).reshape(b, levels, n*n, n*n)
                        channel = (xp.asarray(self._optical[:levels]) @ parts).sum(axis=1)
                    maps[label] = (k, reset @ channel)
                word = xp.eye(n*n)
                for label in sequence:
                    word = maps[label][1] @ word
                rho = xp.broadcast_to(xp.asarray(start).reshape(1, n*n, 1), (b, n*n, 1))
                rho = _repeat(word, rho, count[sl].astype(np.int64)-1, xp)
                before[sl] = host(rho.reshape(b, n, n))
                for j, label in enumerate(sequence):
                    k, channel = maps[label]
                    blocks = k @ rho.reshape(b, 1, n, n) @ _adjoint(k)
                    bright[sl, j] = host(xp.trace(blocks[:, 0], axis1=-2, axis2=-1)).real
                    if spectator is not None:
                        spectator[sl, j] = host(xp.trace(blocks[:, 2], axis1=-2, axis2=-1)).real
                    if photons is not None:
                        photons[sl, j] = host(xp.einsum('aij,baji->b', xp.asarray(self._gate[:levels]),
                                                        blocks)).real
                    if prepared is not None:
                        prepared[sl, j] = host(xp.einsum('aij,baji->b', xp.asarray(self._prepared[:levels]),
                                                         blocks)).real
                    rho = channel @ rho
                after[sl] = host(rho.reshape(b, n, n))
        for state in [before, after]:
            if (np.max(abs(np.trace(state, axis1=-1, axis2=-2)-1.)) > 1.e-7
                    or not np.isfinite(state).all() or np.linalg.eigvalsh(state).min() < -1.e-8):
                raise ArithmeticError('nuclear map lost normalization or positivity')
        return Transfer(bright, spectator, photons, prepared, NuclearState(before, self.axis),
                        NuclearState(after, self.axis))
