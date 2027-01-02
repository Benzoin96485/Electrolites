"""Spin-selective recombination of two spin-half radicals.

Frequencies in cyclic MHz, fields in tesla, times in microseconds, rates
in inverse microseconds. See docs/M3_ANISO_RADICAL_PAIR.md.
"""
from dataclasses import dataclass
from math import prod

import numpy as np
from pyscf.data import nist
from scipy.linalg import expm, solve_sylvester
from scipy.stats import qmc

from . import aniso, aniso_hyperfine_epr as hf
from ._radical_pair_trace import QuantumTrace, Trace
from .aniso_endor import MUB_MHZ_T, _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import MU_N_MHZ_T, _integer
from .aniso_zeem import _blocks

__all__ = ['Radical', 'Pair', 'Reaction', 'QuantumTrace', 'Trace']

_SPIN = aniso._spin(.5)
_SS = np.array([[np.kron(s, np.eye(2)) for s in _SPIN],
                [np.kron(np.eye(2), s) for s in _SPIN]])
_PS = .25*np.eye(4)-np.einsum('aij,ajk->ik', _SS[0], _SS[1])


@dataclass(frozen=True)
class Radical:
    """One local electron spin with g[field, spin] and hf.Nucleus objects."""
    g: object = aniso.GE
    nuclei: tuple = ()
    spin_weights: tuple | None = None

    @classmethod
    def from_kramers(cls, tensors, spins, *, quadrupoles=None):
        """Orient a spin-like Kramers doublet using its projected true spin.

        tensors comes from kramers_tensors, spins maps atom index to I.
        Any quadrupoles map the same atom indices to I.Q.I tensors in MHz.
        The polar factor removes the arbitrary electronic basis rotation
        simultaneously from g and all hyperfine operators.
        """
        u, w, vt = np.linalg.svd(tensors.g.parts['spin']/aniso.GE)
        frame = u @ vt
        if min(w) < 1.e-7 or np.linalg.det(frame) < 0:
            raise ValueError('the projected spin does not define a proper radical frame')
        q = {} if quadrupoles is None else quadrupoles
        if not set(q).issubset(spins) or not set(spins).issubset(tensors.hyperfine):
            raise ValueError('inconsistent atom selections for nuclear interactions')
        nuclei = tuple(hf.Nucleus(spin, tensors.isotopes[i][1],
                                  frame @ tensors.hyperfine[i].matrix.T, q.get(i))
                       for i, spin in spins.items())
        return cls(tensors.g.matrix @ frame.T, nuclei, tuple(w))


@dataclass(frozen=True)
class Reaction:
    """Absolute singlet/triplet products, persistent population and transient traces."""
    singlet_yield: float
    triplet_yield: float
    unreacted: float
    mean_lifetime_us: float
    times_us: np.ndarray
    singlet: np.ndarray
    triplet: np.ndarray

    @property
    def survival(self):
        return self.singlet+self.triplet


def _decaying_basis(h, active):
    """Remove exact eigenvectors in the kernel of the only reactive projector."""
    w, frame = np.linalg.eigh(active)
    bright, inactive = frame[:, w > .5], frame[:, w <= .5]
    # Diagonalize the inactive block first. Its eigenvectors are dark
    # exactly when the Hamiltonian also has zero coupling out of it.
    # Resolving the full H first can spuriously mix nearby bright states.
    e, u = np.linalg.eigh(inactive.conj().T @ h @ inactive)
    basis = inactive @ u
    tol = 64*len(h)*np.finfo(float).eps*max(1., np.linalg.norm(h, ord=np.inf))
    keep = [bright]
    links = bright.conj().T @ h @ basis
    for sl in _blocks(e, tol):
        _, s, vh = np.linalg.svd(links[:, sl], full_matrices=False)
        keep.append(basis[:, sl] @ vh[s > tol].conj().T)
    return np.hstack(keep)


def _one(h, projectors, rates, fraction, t):
    """Dense integrated Sylvester equation and unnormalized finite-time propagation."""
    n = len(h)//4
    ps, pt = projectors
    rho = (ps*fraction+pt*((1-fraction)/3))/n
    decay = rates[0]*ps+rates[1]*pt
    generator = -2j*np.pi*h-.5*decay
    obs = np.empty((2, len(t)))
    for i, value in enumerate(t):
        u = expm(generator*value)
        obs[:, i] = np.einsum('aij,ji->a', projectors, u @ rho @ u.conj().T).real
    if max(rates) == 0.:
        return np.r_[0., 0., 1., np.inf, obs.ravel()]
    dark = 0.
    if min(rates) == 0.:
        active = int(rates[0] == 0.)
        v = _decaying_basis(h, projectors[active])
        dark = (len(h)-v.shape[1])*((1-fraction)/(3*n) if active == 0 else fraction/n)
        if dark > 0.:
            yields = np.zeros(2)
            yields[active] = 1.-dark
            return np.r_[yields, dark, np.inf, obs.ravel()]
        generator = v.conj().T @ generator @ v
        rho = v.conj().T @ rho @ v
        projectors = v.conj().T @ projectors @ v
    integrated = solve_sylvester(generator, generator.conj().T, -rho)
    areas = np.einsum('aij,ji->a', projectors, integrated).real
    return np.r_[rates*areas, dark, areas.sum(), obs.ravel()]


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def _ensemble(h, projectors, rates, fraction, t):
    """Batched electron and selected nucleus mode expansion with a defective-mode fallback."""
    if min(rates) == 0.:
        return sum(_one(x, projectors, rates, fraction, t) for x in h)
    ps, pt = projectors
    rho = (ps*fraction+pt*((1-fraction)/3))/(len(ps)//4)
    generator = -2j*np.pi*h-.5*(rates[0]*ps+rates[1]*pt)
    eigen, u = np.linalg.eig(generator)
    good = (np.linalg.cond(u) < 1.e4) & (eigen.real.max(axis=1) < 0.)
    result = np.zeros(4+2*len(t))
    for x in h[~good]:
        result += _one(x, projectors, rates, fraction, t)
    if np.any(good):
        eigen, u = eigen[good], u[good]
        back = np.linalg.inv(u)
        density = back @ rho @ _adjoint(back)
        op = _adjoint(u[:, None]) @ projectors @ u[:, None]
        coeff = op.swapaxes(-1, -2)*density[:, None]
        freq = eigen[:, :, None]+eigen[:, None, :].conj()
        areas = -np.sum(coeff/freq[:, None], axis=(0, 2, 3)).real
        result[:2] += rates*areas
        result[3] += areas.sum()
        transient = result[4:].reshape(2, len(t))
        for i, value in enumerate(t):
            transient[:, i] += np.einsum('naij,nij->a', coeff, np.exp(freq*value)).real
    return result


def _frozen(terms, count, seed):
    """Uniform independent directions, spin lengths sqrt(I(I+1))."""
    sample = qmc.Sobol(2*len(terms), scramble=True, seed=seed)
    shifts = np.zeros((count, 2, 3))
    for start in range(0, count, 1024):
        part = shifts[start:start+1024]
        points = sample.random(len(part))
        for k, (side, spin, a) in enumerate(terms):
            z = 2*points[:, 2*k]-1.
            phi = 2*np.pi*points[:, 2*k+1]
            xy = np.sqrt(1.-z*z)
            axis = np.column_stack((xy*np.cos(phi), xy*np.sin(phi), z))
            part[:, side] += np.sqrt(spin*(spin+1))*(axis @ a.T)
    return shifts


class Pair:
    """Two electron doublets plus explicit quantum or frozen nuclear spins.

    coupling_mhz appears as +S_left.J.S_right. Provide separation_nm for
    an additional point dipole computed using the two g tensors. With
    frozen_samples, replace all nuclei except quantum_sites by static
    spin vectors. quantum_sites is a list of (side, local index), with
    side 0 or 1 and zero-based local indices. Reuse the same object
    across fields to retain common integration points.
    """

    def __init__(self, left, right, *, coupling_mhz=0., separation_nm=None,
                 max_states=256, frozen_samples=None, quantum_sites=(), seed=0):
        g = np.stack([hf._tensor(r.g, 'g') for r in (left, right)])
        coupling = hf._tensor(coupling_mhz, 'electron coupling')
        if separation_nm is not None:
            r = _real(separation_nm, 'separation_nm')
            d = np.linalg.norm(r)
            if r.shape != (3,) or not np.isfinite(d) or d < 1.e-9:
                raise ValueError('provide a nonzero Cartesian separation in nm')
            dip = aniso.DIPOLAR*hf.MHZ_PER_CM*(nist.BOHR/10./d)**3
            coupling = coupling+dip*g[0].T @ (np.eye(3)-3*np.outer(r/d, r/d)) @ g[1]
        self.coupling_mhz = coupling
        base = np.einsum('ab,aij,bjk->ik', coupling, _SS[0], _SS[1])
        zeeman = MUB_MHZ_T*np.einsum('sab,sbij->aij', g, _SS)
        keep = set()
        for side, i in quantum_sites:
            key = (_integer(side, 'side', 0), _integer(i, 'nuclear index', 0))
            if key in keep or frozen_samples is None:
                raise ValueError('select distinct retained sites with frozen_samples')
            keep.add(key)
        nuclei, terms = [], []
        for side, r in enumerate((left, right)):
            for i, site in enumerate(r.nuclei):
                hf._dimension(site.spin)
                _scalar(site.g_n, 'g_n')
                a = hf._tensor(site.a_mhz, 'A')
                if frozen_samples is None or (side, i) in keep:
                    keep.discard((side, i))
                    nuclei.append((side, site, a))
                else:
                    if site.q_mhz is not None:
                        raise ValueError('use quantum nuclei for quadrupole coupling')
                    terms.append((side, site.spin, a))
        if keep:
            raise ValueError('unknown retained quantum site')
        dims = [4]+[hf._dimension(n.spin) for _, n, _ in nuclei]
        self.frozen_shifts_mhz = None
        if frozen_samples is not None:
            count = _integer(frozen_samples, 'frozen_samples')
            if not terms or count & (count-1):
                raise ValueError('supply frozen nuclei and a power-of-two sample count')
            self.frozen_shifts_mhz = _frozen(terms, count, _integer(seed, 'seed', 0))
        self.dimension = prod(dims)
        if self.dimension > _integer(max_states, 'max_states'):
            raise ValueError(f'need {self.dimension} states, exceeds max_states')
        self._h = aniso._embed(base, [0], dims)
        self._b = np.array([aniso._embed(x, [0], dims) for x in zeeman])
        ps = aniso._embed(_PS, [0], dims)
        self._projectors = np.stack([ps, np.eye(self.dimension)-ps])
        if frozen_samples is not None:
            self._shift_ops = np.array([[aniso._embed(x, [0], dims) for x in spin]
                                        for spin in _SS])
        for k, (side, site, a) in enumerate(nuclei, 1):
            s = aniso._spin(site.spin)
            q = hf._quadratic(s, site.q_mhz, 'Q')
            self._h += aniso._embed(q, [k], dims)
            pair = np.einsum('ab,aij,bkl->ikjl', a, _SS[side], s)
            self._h += aniso._embed(pair.reshape(4*dims[k], -1), [0, k], dims)
            for m in range(3):
                self._b[m] -= MU_N_MHZ_T*site.g_n*aniso._embed(s[m], [k], dims)

    def evaluate(self, field_t, *, ks_per_us, kt_per_us, initial_singlet=1., times_us=()):
        """Haberkorn evolution and infinite-time products at one Cartesian field.

        Initially mix the singlet with the unpolarized triplet, with all
        nuclei maximally mixed. A surviving fraction gives infinite mean
        lifetime. Times are measured from preparation.
        """
        field = _real(field_t, 'field_t')
        if field.shape != (3,):
            raise ValueError('use a Cartesian magnetic field in tesla')
        fraction = _scalar(initial_singlet, 'initial_singlet', nonnegative=True)
        if fraction > 1.:
            raise ValueError('initial_singlet cannot exceed one')
        rates = np.array([_scalar(k, 'rate', nonnegative=True) for k in (ks_per_us, kt_per_us)])
        t = np.atleast_1d(times_us)
        if t.ndim != 1 or t.dtype.kind not in 'fiu' or not np.isfinite(t).all() or np.any(t < 0):
            raise ValueError('provide nonnegative finite times')
        h = self._h+np.einsum('a,aij->ij', field, self._b)
        if self.frozen_shifts_mhz is None:
            result = _one(h, self._projectors, rates, fraction, t)
        else:
            shifts = self.frozen_shifts_mhz
            result = np.zeros(4+2*len(t))
            batch = min(2048, max(1, 2**17//self.dimension**2))
            for start in range(0, len(shifts), batch):
                matrices = h+np.einsum('nsa,saij->nij', shifts[start:start+batch], self._shift_ops)
                result += _ensemble(matrices, self._projectors, rates, fraction, t)
            result /= len(shifts)
        if (not np.isfinite(result[:3]).all() or min(result[:3]) < -1.e-8
                or abs(sum(result[:3])-1.) > 1.e-7 or not result[3] > 0.):
            raise ArithmeticError('ill-conditioned reaction integral, check frequencies and rates')
        return Reaction(*result[:4], t.astype(float), *result[4:].reshape(2, len(t)))
