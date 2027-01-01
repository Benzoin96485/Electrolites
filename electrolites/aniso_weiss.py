"""Ordered and paramagnetic branches of a quantum molecular-field model.

Each entry of the magnetic cell is a complete finite manifold. Intercell
exchange acts on the spin operators by default. See
docs/M3_ANISO_WEISS.md for signs,
stability, derivative conventions and the limitations of the phase search.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq, root
from scipy.special import xlogy

from . import aniso
from .qdpt import _thermal_response


def _real(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in 'fiu' or not np.all(np.isfinite(a)):
        raise ValueError(f'give real finite {name}')
    return a.astype(float)


def _temperature(t):
    t = _real(t, 'temperature')
    if t.ndim or t <= 0.:
        raise ValueError('give a positive temperature in K')
    return float(t)


def _sqrt(r):
    w, v = np.linalg.eigh((r+r.T)/2)
    if w[0] < -1.e-10*max(w[-1], 1.):
        raise ArithmeticError('negative eigenvalue in a local response')
    return (v*np.sqrt(np.maximum(0., w))) @ v.T


@dataclass(frozen=True)
class Instability:
    """Soft spin modes of the zero-spin solution, in cell Cartesian order."""
    temperature: float
    largest_eigenvalue: float
    spin_modes: np.ndarray

    @property
    def projector(self):
        """Basis-independent projector on the leading spin modes."""
        modes = self.spin_modes.reshape(len(self.spin_modes), 3*self.spin_modes.shape[1])
        return modes.T @ modes


@dataclass(frozen=True)
class State:
    """One stationary product ensemble. Extensive quantities are per cell."""
    temperature: float
    field_t: np.ndarray
    spin: np.ndarray
    molecular_field_cm: np.ndarray
    local_moment_mu_b: np.ndarray
    free_energy_cm: float
    entropy_kb: float
    residual: float
    stability_eigenvalues: np.ndarray
    stability: str
    regular_projector: np.ndarray
    _response: np.ndarray

    @property
    def moment_mu_b(self):
        return self.local_moment_mu_b.sum(axis=0)

    @property
    def internal_energy_cm(self):
        """Mean energy including the external field and half the feedback."""
        return self.free_energy_cm+aniso.KB_CM*self.temperature*self.entropy_kb

    @property
    def susceptibility_cm3_mol(self):
        """Uniform isothermal tensor along this branch in cm^3 per mole of cells."""
        if self.stability == 'unstable':
            raise ValueError('unstable stationary point')
        if np.trace(self.regular_projector) < 2.5:
            raise ValueError('a soft mode couples to the field, use longitudinal_cm3_mol')
        return self._response.copy()

    def longitudinal_cm3_mol(self, direction):
        """Longitudinal derivative when the driving direction has no soft projection."""
        n = aniso._field(_real(direction, 'direction'))
        if not np.any(n):
            raise ValueError('direction must be nonzero')
        n /= np.linalg.norm(n)
        if self.stability == 'unstable':
            raise ValueError('unstable stationary point')
        if np.linalg.norm(n-self.regular_projector @ n) > 1.e-8:
            raise ValueError('direction couples to a soft mode')
        return float(n @ self._response @ n)


@dataclass(frozen=True)
class Search:
    """Distinct stationary points reached by a finite set of starting spins."""
    stationary: tuple[State, ...]
    failed_seeds: int
    tied: tuple[State, ...]

    @property
    def lowest(self):
        """One representative of the lowest admissible free energy reached."""
        return self.tied[0]


@dataclass
class _Point:
    spin: np.ndarray
    local_moment: np.ndarray
    free: float
    entropy: float
    aa: np.ndarray
    ss: np.ndarray
    sa: np.ndarray


class Weiss:
    """One or more quantum sites, once each per magnetic cell.

    zj_cm[i,j] maps the spin expectation on j to a molecular field
    coupled as -h_i.S_i on i. Give all blocks, including reverse bonds,
    as a real (nsites, nsites, 3, 3) array in cm^-1. For one manifold a
    scalar, three diagonal values or a symmetric tensor is sufficient.
    Diagonal blocks represent neighbors of the same sublattice.

    Set operator='moment' for coupling of the physical moments
    -(L + g_e S) in Bohr magnetons. In this convention the order
    parameter (spin, spin_modes, seeds) refers to these moments.
    """

    def __init__(self, models, zj_cm, *, operator='spin'):
        if isinstance(models, aniso.SpinOrbitModel):
            models = [models]
        self.models = tuple(models)
        n = len(self.models)
        if not n or not all(isinstance(m, aniso.SpinOrbitModel) for m in self.models):
            raise ValueError('give at least one spin-orbit model')
        if any(len(m.parts) != 1 or m.parts[0][0] != 1 for m in self.models):
            raise ValueError('use complete manifolds without thermodynamic corrections')
        j = _real(zj_cm, 'exchange')
        if n == 1 and j.ndim < 3:
            j = aniso._tensor(j)[None, None]
        if j.shape != (n, n, 3, 3):
            raise ValueError('give (site, site, xyz, xyz) exchange blocks')
        j = j.transpose(0, 2, 1, 3).reshape(3*n, 3*n)
        if not np.allclose(j, j.T, rtol=1.e-12, atol=1.e-12):
            raise ValueError('reciprocal exchange requires J_ji = J_ij.T')
        self._j = .5*(j+j.T)
        self._shape = (n, 3)
        if operator not in ('spin', 'moment'):
            raise ValueError('choose spin or moment for the molecular field')
        self.operator = operator
        order = [m.spin if operator == 'spin' else -m.moment for m in self.models]
        self._ops = tuple(np.concatenate((m.moment, v)) for m, v in zip(self.models, order, strict=True))
        self._smax = np.array([np.max(abs(np.linalg.eigvalsh(v))) for v in order])

    @classmethod
    def from_pairs(cls, models, interactions, *, operator='spin'):
        """Add each neighbor sum (i, j, scalar/diagonal/tensor) once.

        The reverse block is generated automatically. A repeated pair
        contributes another neighbor sum. A self block is added once.
        """
        models = tuple(models)
        n = len(models)
        j = np.zeros((n, n, 3, 3))
        for a, b, tensor in interactions:
            if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool)
                   or not 0 <= i < n for i in (a, b)):
                raise ValueError('invalid sublattice index')
            v = aniso._tensor(_real(tensor, 'exchange'))
            j[a, b] += v
            if a != b:
                j[b, a] += v.T
        return cls(models, j, operator=operator)

    def _eval(self, t, b, s):
        kt = aniso.KB_CM*t
        phi = (self._j @ s).reshape(self._shape)
        free = 0.
        entropy = 0.
        means, rs = [], []
        for m, ops, h in zip(self.models, self._ops, phi, strict=True):
            x = np.r_[aniso.MUB_CM*b, -h]
            ham = np.diag(m.energies_cm)+np.einsum('a,aij->ij', x, ops)
            _, p, f, mean, r = _thermal_response(ham, ops, kt)
            free += f
            entropy -= xlogy(p, p).sum()
            means.append(mean)
            rs.append((r+r.T)*.5)
        means = np.array(means)
        rs = np.array(rs)
        return _Point(means[:, 3:].ravel(), -means[:, :3], free, float(entropy),
                      rs[:, :3, :3].sum(axis=0), block_diag(*rs[:, 3:, 3:]),
                      rs[:, 3:, :3].reshape(-1, 3))

    def instability(self, temperature):
        """Largest feedback eigenvalue at zero field and zero spin.

        A value above one signals an instability. The corresponding
        spin modes have axes (mode, site, xyz). At zero feedback no
        ordering direction is distinguished.
        """
        t = _temperature(temperature)
        pt = self._eval(t, np.zeros(3), np.zeros(len(self._j)))
        if np.max(abs(pt.spin)) > 1.e-8:
            raise ValueError('zero spin is not a stationary state at this temperature')
        d = _sqrt(pt.ss)
        w, v = np.linalg.eigh(d @ self._j @ d)
        keep = np.isclose(w, w[-1], rtol=1.e-9, atol=1.e-11)
        modes = d @ v[:, keep]
        u, sigma, _ = np.linalg.svd(modes, full_matrices=False)
        modes = u[:, sigma > sigma[0]*1.e-10].T.reshape(-1, *self._shape)
        return Instability(t, float(w[-1]), modes)

    def critical_temperature(self, low, high):
        """Continuous zero-spin instability in a supplied temperature bracket."""
        a, b = _temperature(low), _temperature(high)
        if a >= b:
            raise ValueError('give ascending temperature limits')
        t = brentq(lambda x: self.instability(x).largest_eigenvalue-1., a, b)
        return self.instability(t)

    def _state(self, t, b, s, tol):
        p = self._eval(t, b, s)
        err = np.linalg.norm(s-p.spin, ord=np.inf)
        if not np.isfinite(err) or err > tol:
            raise RuntimeError(f'molecular field residual {err:g} exceeds {tol:g}')
        j = self._j
        d = _sqrt(p.ss)
        w, v = np.linalg.eigh(np.eye(len(s))-d @ j @ d)
        # Work on the support of the local response. A collective zero
        # mode matters only if a uniform field couples to it.
        floor = 1.e-8
        stability = 'unstable' if w[0] < -floor else 'marginal' if w[0] <= floor else 'stable'
        keep = abs(w) > floor
        g = j @ p.sa
        x = v.T @ d @ g
        chi = p.aa + p.sa.T @ g + x[keep].T @ (x[keep]/w[keep, None])
        reg = np.eye(3)
        if not keep.all():
            _, sv, axes = np.linalg.svd(x[~keep], full_matrices=False)
            active = axes[sv > 1.e-8*max(1., np.linalg.norm(x))]
            reg -= active.T @ active
        chi = reg @ ((chi+chi.T)*.5) @ reg
        free = float(p.free+.5*s @ j @ s)
        return State(t, b, p.spin.reshape(self._shape), (j @ s).reshape(self._shape),
                     p.local_moment, free, p.entropy, float(err), w, stability, reg,
                     chi*aniso.MUB_CM*aniso.MOLAR)

    def _seed(self, spin):
        s = _real(spin, 'initial spins')
        if s.shape != self._shape and not (self._shape[0] == 1 and s.shape == (3,)):
            raise ValueError('give an initial spin vector for each site')
        return s.ravel()

    def stationary(self, temperature, field=(0., 0., 0.), *, spin=None):
        """Solve a local branch from initial spin expectations.

        Retains unstable stationary points for diagnostics. The seed
        need not be the spin of a realizable density matrix.
        """
        t = _temperature(temperature)
        b = aniso._field(_real(field, 'field'))
        s = np.zeros(len(self._j)) if spin is None else self._seed(spin)
        tol = max(2.e-11, 6.e-15*max(m.energies_cm[-1] for m in self.models)/(aniso.KB_CM*t))
        if tol > 1.e-6:
            raise ValueError('temperature too small relative to retained energy span')

        def equation(y):
            p = self._eval(t, b, y)
            return y-p.spin, np.eye(len(y))-p.ss @ self._j

        y = root(equation, s, jac=True, options=dict(xtol=1.e-11, maxfev=150)).x
        return self._state(t, b, y, tol)

    def search(self, temperature, field=(0., 0., 0.), *, seeds=(), automatic=True,
               energy_tolerance_cm=1.e-9):
        """Search for competing phases, retaining metastable and unstable roots.

        Automatic seeds explore both signs of positive feedback modes
        and the applied-field solution without feedback. Supply other
        patterns or continued solutions with seeds. There is no guarantee
        of exhaustive coverage for a general lattice.
        """
        t = _temperature(temperature)
        b = aniso._field(_real(field, 'field'))
        eps = _real(energy_tolerance_cm, 'energy tolerance')
        if eps.ndim or eps < 0. or not isinstance(automatic, (bool, np.bool_)):
            raise ValueError('give nonnegative energy tolerance and boolean automatic')
        guesses = [self._seed(s) for s in seeds]
        if automatic:
            zero = np.zeros(len(self._j))
            guesses.append(zero)
            for h in ([b, np.zeros(3)] if np.any(b) else [b]):
                p = self._eval(t, h, zero)
                guesses.append(p.spin)
                d = _sqrt(p.ss)
                w, v = np.linalg.eigh(d @ self._j @ d)
                for u in v[:, w > 1.e-10].T:
                    axis = (d @ u).reshape(self._shape)
                    norm = np.linalg.norm(axis, axis=1)
                    if not np.any(norm):
                        continue
                    # Preserve relative site amplitudes and avoid tiny
                    # seeds when the zero-spin state is an unstable root.
                    mode = (axis*np.max(self._smax)/max(norm)).ravel()
                    guesses.extend([mode, -mode])
        used, states, failed = [], [], 0
        for guess in guesses:
            if any(np.max(abs(guess-g)) < 1.e-10 for g in used):
                continue
            used.append(guess)
            try:
                r = self.stationary(t, b, spin=guess.reshape(self._shape))
            except RuntimeError:
                failed += 1
                continue
            if not any(np.max(abs(r.spin-other.spin)) < 1.e-7 for other in states):
                states.append(r)
        states.sort(key=lambda state: state.free_energy_cm)
        admitted = [s for s in states if s.stability != 'unstable']
        if not admitted:
            raise RuntimeError('no locally admissible solution reached, supply additional seeds')
        tied = tuple(s for s in admitted if s.free_energy_cm <= admitted[0].free_energy_cm+eps)
        return Search(tuple(states), failed, tied)
