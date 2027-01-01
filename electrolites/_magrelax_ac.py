"""Small-signal spin susceptibility from a Gibbs-preserving Markov equation.

For a field perturbation b exp(+i omega t), linearizing L(B) rho_eq(B) = 0
gives the source -L d rho_eq/dB. Each mode of -L with eigenvalue z then
responds with z/(z+i omega). See docs/M3_AC_MAGNETISM.md for assumptions.
"""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from ._magrelax_kinetics import Population, _real_array
from ._magrelax_secular import Secular
from ._population import host
from .aniso import KB_CM, MOLAR, MUB_CM

_SCALE = MUB_CM * MOLAR


@dataclass(frozen=True)
class ACSignal:
    """Molar susceptibility for one drive and readout, in cgs cm^3/mol."""

    hz: np.ndarray
    susceptibility_cm3_mol: np.ndarray

    @property
    def in_phase_cm3_mol(self):
        return self.susceptibility_cm3_mol.real

    @property
    def loss_cm3_mol(self):
        """Sine quadrature. For parallel axes positive loss means absorption."""
        return -self.susceptibility_cm3_mol.imag

    @property
    def phase_lag_rad(self):
        """Lag for a cosine drive, in radians. Undefined for a zero signal."""
        z = self.susceptibility_cm3_mol
        return np.where(z == 0., np.nan, -np.angle(z))


@dataclass(frozen=True)
class ACResponse:
    """Complex tensor, output axis first, in cgs cm^3/mol.

    Frequency-dependent tensors have shape hz.shape + (3, 3).
    The static, isothermal, adiabatic and blocked tensors are 3 by 3.
    Mixing is instantaneous for populations and dynamical for secular
    solutions. Blocked weight is absent from the driven response at all
    frequencies, including zero.
    """

    hz: np.ndarray
    field: np.ndarray
    temperature: float
    method: str
    device: str
    stationary_count: int
    relaxing_cm3_mol: np.ndarray
    mixing_cm3_mol: np.ndarray
    adiabatic_cm3_mol: np.ndarray
    blocked_cm3_mol: np.ndarray
    static_cm3_mol: np.ndarray

    @property
    def isothermal_cm3_mol(self):
        """Equilibrium derivative, allowing all conserved weights to readjust."""
        return self.static_cm3_mol + self.blocked_cm3_mol

    @property
    def susceptibility_cm3_mol(self):
        return self.relaxing_cm3_mol + self.mixing_cm3_mol

    def project(self, direction=None, *, readout=None):
        """Project on unit vectors. Defaults to a drive along B and parallel readout."""
        from .magrelax import _direction

        b = _direction(self.field if direction is None else direction)
        a = b if readout is None else _direction(readout)
        value = np.einsum("a,...ab,b->...", a, self.susceptibility_cm3_mol, b)
        return ACSignal(self.hz, value)


def _thermal(e, p, row, col, kt):
    """Positive divided difference of the canonical occupations, times units."""
    x = abs(e[row]-e[col]) / kt
    w = np.divide(-np.expm1(-x), x, where=x != 0., out=np.ones_like(x))
    return np.sqrt((_SCALE/kt)*np.maximum(p[row], p[col])*w)


def _dyads(a):
    """Readout times conjugate drive for each mode, retaining circular phases."""
    return a.T[:, :, None] * a.T.conj()[:, None, :]


def _center(mu, p):
    # Subtract a common offset before the thermal mean for large moments.
    x = mu-mu[:, :1]
    return x-(x @ p)[:, None]


def _slow(x, vectors, count):
    """Project centered, thermally weighted moments on decaying modes."""
    amplitudes = x.conj() @ vectors
    blocked = np.zeros((3, 3))
    if count > 1:
        # The orthogonal residual avoids subtracting nearly equal covariances.
        residual = x.conj() - amplitudes @ vectors.conj().T
        blocked = (residual @ residual.conj().T).real
    return _dyads(amplitudes).real, blocked


def _population_modes(pop, moments, op):
    e, p, kt = pop.energies_cm, pop.equilibrium, KB_CM*pop.temperature
    if moments is None:
        raise ValueError("supply physical magnetic moments in mu_B")
    mu = _real_array(moments, "moments")
    if mu.shape != (3, len(p)):
        raise ValueError("moments must have shape (3, number of states)")
    x = _center(mu, p) * np.sqrt((_SCALE/kt)*p)
    weights, blocked = _slow(x, pop.vectors, pop.stationary_count)
    adiabatic = np.zeros((3, 3))
    if op is not None:
        if np.any(np.diff(e) <= 32*np.finfo(float).eps*max(1., e[-1])):
            raise ValueError("degenerate magnetic levels require model.secular")
        i, j = np.triu_indices(len(e), 1)
        z = op[:, i, j]*_thermal(e, p, i, j, kt)
        adiabatic = 2*(z.conj() @ z.T).real
    return pop.rates, weights, blocked, adiabatic


def _secular_modes(q):
    """Keep both parts of each residue, using the positive Bohr sector once."""
    if q.magnetic_moment is None:
        raise ValueError("no magnetic moment operator was supplied")
    mu = q.magnetic_moment.copy()
    e, p, kt = q.energies_cm, q.equilibrium, KB_CM*q.temperature
    diag = np.arange(len(p))
    mu[:, diag, diag] = _center(mu[:, diag, diag], p)
    poles, rates, terms = [], [], []
    for s in q.sectors:
        if s.frequency_cm < 0.:
            continue
        x = mu[:, s.row, s.col] * _thermal(e, p, s.row, s.col, kt)
        if s.frequency_cm == 0.:
            active = s.decay_rates > 0.
            count = int((~active).sum())
            weights, blocked = _slow(x, s.vectors[:, active], count)
            slow = s.decay_rates[active], weights, blocked, count
        else:
            poles.extend([100*c*s.frequency_cm]*len(s.row))
            rates.extend(s.decay_rates)
            terms.append(_dyads(x.conj() @ s.vectors))
    residues = np.concatenate(terms) if terms else np.empty((0, 3, 3), complex)
    return slow, (np.asarray(rates), np.asarray(poles), residues)


def _sum_modes(f, rates, weights, xp, poles=None):
    """Batched 3x3 modal sum, preserving small relaxation rates and detunings."""
    out = np.zeros((f.size, 9), complex)
    keep = np.any(weights != 0., axis=(1, 2))
    if not np.any(keep):
        return out.reshape(f.shape+(3, 3))
    if poles is not None:
        if np.intersect1d(f, poles[keep & (rates == 0.)]).size:
            raise ValueError("an undamped coherence is resonant with the drive")
        nu = xp.asarray(poles[keep])
    g = xp.asarray(rates[keep])
    w = xp.asarray(weights[keep].reshape(-1, 9))
    # Bound temporary frequency-by-mode arrays independently of sweep size.
    block = max(1, (65536 if xp is np else 524288)//len(g))
    for start in range(0, f.size, block):
        sl = slice(start, start+block)
        hz = xp.asarray(f.ravel()[sl, None])
        scale = xp.maximum(g, hz)
        if poles is not None:
            scale = xp.maximum(scale, nu)
        a, b = g/scale, (2*np.pi)*(hz/scale)
        if poles is None:
            result = (a/(a+1j*b)) @ w
        else:
            # Pair the +Omega and -Omega fractions analytically. Subtract in
            # Hz before scaling to resolve a narrow line close to resonance.
            u = (2*np.pi)*(nu/scale)
            delta = (2*np.pi)*((hz-nu)/scale)
            den = (a+1j*(b+u))*(a+1j*delta)
            even = (2*(a*a+u*u+1j*a*b))/den
            odd = (-2j*u*b)/den
            result = even @ w.real + odd @ w.imag
        out[sl] = host(result)
    out[f.ravel() == 0.] = weights.real.sum(axis=0).ravel()*(1 if poles is None else 2)
    if not np.isfinite(out).all():
        raise ArithmeticError("susceptibility outside floating-point range")
    return out.reshape(f.shape+(3, 3))


def ac_susceptibility(dynamics, hz, *, moments=None, device="cpu"):
    """Linear AC susceptibility for an exp(+i omega t) drive at ordinary Hz.

    Pass the result of model.secular for all coherences, or model.rates
    for nondegenerate populations plus adiabatic level mixing well below
    electronic resonances. For a bare Population, supply physical diagonal
    moments in mu_B, shape (3, states), with a fixed classical state basis.
    Device selects CPU or GPU for the frequency sums. Returns host tensors.
    """
    from .magrelax import Relaxation

    f = _real_array(hz, "frequency")
    if not f.size or np.any(f < 0.):
        raise ValueError("supply nonnegative frequencies in Hz")
    if moments is not None and not isinstance(dynamics, Population):
        raise ValueError("only a bare Population accepts separate moments")
    if device == "gpu":
        import cupy as xp
    elif device == "cpu":
        xp = np
    else:
        raise ValueError("device must be cpu or gpu")
    if isinstance(dynamics, Secular):
        method = "secular"
        field, t = dynamics.field, dynamics.temperature
        (rates, weights, blocked, count), (decay, poles, residues) = _secular_modes(dynamics)
        adiabatic = 2*residues.real.sum(axis=0)
        mixing = _sum_modes(f, decay, residues, xp, poles)
    else:
        method = "population"
        if isinstance(dynamics, Relaxation):
            pop, field = dynamics.total, dynamics.field
            moments, op = dynamics.magnetic_moments, dynamics.moment_operator
            if op is None:
                raise ValueError("no magnetic moment operator was supplied")
        elif isinstance(dynamics, Population):
            pop, field, op = dynamics, np.zeros(3), None
        else:
            raise TypeError("expected a Relaxation, Secular or Population solution")
        t, count = pop.temperature, pop.stationary_count
        rates, weights, blocked, adiabatic = _population_modes(pop, moments, op)
        mixing = np.broadcast_to(adiabatic, f.shape+(3, 3))
    relaxing = _sum_modes(f, rates, weights, xp)
    static = adiabatic + weights.sum(axis=0)
    return ACResponse(f, field, t, method, device, count, relaxing, mixing, adiabatic, blocked, static)
