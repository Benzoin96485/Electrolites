"""Linear spin waves from a periodic product of local quantum states.

Exchange, local energies and magnon frequencies in cm^-1, fields in T,
moments in Bohr magnetons, momenta in reciprocal lattice units. See
docs/M3_ANISO_SPIN_WAVE.md for phase, stability and scattering conventions.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from . import aniso
from .aniso_dipolar_lattice import DipolarLattice, GAMMA, _qpoint
from .aniso_ins import MEV_PER_CM, _factors, _real, _scalar


def _bonds(exchange, n):
    """One representative per undirected bond, with reverse generated here."""
    used = set()
    bonds = []
    for i, j, cell, value in exchange:
        if any(not isinstance(k, (int, np.integer)) or isinstance(k, bool)
               or not 0 <= k < n for k in (i, j)):
            raise ValueError('invalid exchange site')
        shift = _real(cell, 'cell translation')
        if shift.shape != (3,) or np.any(shift != np.rint(shift)):
            raise ValueError('give an integer cell translation')
        if i == j and not shift.any():
            raise ValueError('put on-site terms in the local Hamiltonian')
        if (i, j, *shift) in used:
            raise ValueError('duplicate exchange bond or its reverse')
        used.add((i, j, *shift))
        used.add((j, i, *-shift))
        bonds.append((i, j, shift, aniso._tensor(_real(value, 'exchange'))))
    return tuple(bonds)


def _blocks(x):
    n = len(x)
    return x.transpose(0, 2, 1, 3).reshape(3*n, 3*n)


def _bogoliubov(h, tol):
    """Positive-frequency eigenvectors of eta H for a semidefinite H.

    On the support H = B B^dagger, solve B^dagger eta B. Zero modes
    are counted separately without dividing by a vanishing norm.
    """
    m = len(h)//2
    eta = np.repeat([1., -1.], m)
    e, u = np.linalg.eigh((h+h.conj().T)/2)
    eps = max(tol, 20*len(h)*np.finfo(float).eps*np.max(abs(e)))
    if e[0] < -eps:
        raise ValueError(f'unstable reference, minimum curvature {e[0]:.9g} cm^-1')
    b = u[:, e > eps]*np.sqrt(e[e > eps])
    y = eta[:, None]*b
    w, z = np.linalg.eigh(b.conj().T @ y)
    keep = w > eps
    w = w[keep]
    v = (y @ z[:, keep])/np.sqrt(w)
    if len(w):
        error = v.conj().T @ (eta[:, None]*v)-np.eye(len(w))
        if np.max(abs(error)) > 1.e-7:
            raise ArithmeticError('unresolved bosonic norm near a soft mode')
    return w, v, float(e[0])


@dataclass(frozen=True)
class Modes:
    """Positive branches only. Each column of vectors has unit boson norm."""
    q_rlu: np.ndarray
    energies_cm: np.ndarray
    vectors: np.ndarray
    moments_mu_b: np.ndarray
    minimum_curvature_cm: float

    @property
    def zero_count(self):
        """Number of zero or unresolved branches in this momentum sector."""
        return self.vectors.shape[0]//2-len(self.energies_cm)

    @property
    def energies_mev(self):
        return self.energies_cm*MEV_PER_CM


@dataclass(frozen=True)
class WaveLines:
    """Signed neutron energy losses and transverse tensors per magnetic cell."""
    q_rlu: np.ndarray
    q_inv_angstrom: np.ndarray
    transfer_cm: np.ndarray
    multiplicity: np.ndarray
    tensor_mu_b2: np.ndarray

    @property
    def transfer_mev(self):
        return self.transfer_cm*MEV_PER_CM

    @property
    def intensity_mu_b2(self):
        """Unpolarized magnetic line weights."""
        return np.trace(self.tensor_mu_b2, axis1=1, axis2=2).real

    @property
    def chiral_mu_b2(self):
        """Vector multiplying the incident polarization."""
        return -2*self.tensor_mu_b2[:, [1, 2, 0], [2, 0, 1]].imag

    def polarized(self, polarization):
        """Incident polarization vector with magnitude <= 1, outgoing spin summed."""
        p = aniso._field(_real(polarization, 'polarization'))
        if np.linalg.norm(p) > 1.+1.e-12:
            raise ValueError('incident polarization cannot exceed one')
        return self.intensity_mu_b2+self.chiral_mu_b2 @ p


class SpinWave:
    """Harmonic fluctuations about a self-consistent product ground state.

    lattice is a DipolarLattice with one local model per site. Specify
    each (i, j, translation, J) once for -X_i.J.X_j, X = spin by default.
    A positive J favors parallel spins. Set dipolar=True for the full
    periodic coupling of magnetic moments. Give one direction per site
    in order to initialize the local ground-state calculation.
    """

    def __init__(self, lattice, exchange=(), *, order=None, order_by='exchange',
                 exchange_operators=None, field_t=GAMMA, dipolar=False,
                 mixing=.5, tolerance=1.e-11, max_cycle=500, threshold_cm=1.e-9):
        if not isinstance(lattice, DipolarLattice):
            raise TypeError('supply a DipolarLattice')
        self.lattice = lattice
        self.models = lattice._local_models()
        n = lattice.nsites
        self.bonds = _bonds(exchange, n)
        if not isinstance(dipolar, (bool, np.bool_)):
            raise ValueError('dipolar must be boolean')
        self.dipolar = bool(dipolar)
        self.field_t = aniso._field(_real(field_t, 'applied field'))
        self.threshold_cm = _scalar(threshold_cm, 'energy threshold')
        mixing = _scalar(mixing, 'mixing')
        tolerance = _scalar(tolerance, 'tolerance')
        if (mixing > 1. or not isinstance(max_cycle, (int, np.integer))
                or isinstance(max_cycle, bool) or max_cycle < 1):
            raise ValueError('mixing must be <= 1 and max_cycle a positive integer')
        if order_by not in ('moment', 'exchange'):
            raise ValueError('order_by must be exchange or moment')
        if exchange_operators is None:
            exchange_operators = [None]*n
        if len(exchange_operators) != n:
            raise ValueError('give exchange operators for every sublattice')
        self._ops = []
        for model, op in zip(self.models, exchange_operators, strict=True):
            levels = len(model.energies_cm)
            if levels < 2:
                raise ValueError('keep at least two states per site')
            x = model.spin if op is None else aniso._vector(op, levels, 'exchange operators')
            self._ops.append(np.concatenate((x, -model.moment)))
        order = None if order is None else _real(order, 'initial order directions')
        if order is not None and order.shape != (n, 3):
            raise ValueError('give an initial direction for each site')
        self._prepare(order, order_by, mixing, tolerance, max_cycle)

    @classmethod
    def from_centers(cls, cell, centers, exchange=(), *, lattice_options=None, **options):
        """Use projected moments and optional custom exchange operators of POLY centers."""
        centers = tuple(centers)
        lattice = DipolarLattice.from_centers(cell, centers, **(lattice_options or {}))
        return cls(lattice, exchange, exchange_operators=[c.exchange for c in centers], **options)

    def _kernels(self, q):
        """Coefficients of +1/2 X.K.X and +1/2 m.C.m in cell phase convention."""
        n = self.lattice.nsites
        x = np.zeros((n, n, 3, 3), complex)
        for i, j, shift, value in self.bonds:
            v = -np.exp(2j*np.pi*np.dot(q, shift))*value
            x[i, j] += v
            x[j, i] += v.conj().T
        c = self.lattice.couplings_cm(q) if self.dipolar else np.zeros_like(x)
        return _blocks(x), _blocks(c)

    def _prepare(self, order, order_by, mixing, tol, max_cycle):
        n = self.lattice.nsites
        mean = np.zeros((n, 6))
        if order is not None:
            for j, (op, axis) in enumerate(zip(self._ops, order, strict=True)):
                if not np.any(axis):
                    raise ValueError('initial directions must be nonzero')
                v = op[:3] if order_by == 'exchange' else op[3:]
                e, u = np.linalg.eigh(np.einsum('a,aij->ij', axis/np.linalg.norm(axis), v))
                if e[-1]-e[-2] < 1.e-11:
                    raise ValueError('initial direction does not select a unique state')
                mean[j] = (u[:, -1].conj() @ op @ u[:, -1]).real

        x, c = self._kernels(np.zeros(3))
        for cycle in range(1, max_cycle+1):
            gradient = np.column_stack(((x.real @ mean[:, :3].ravel()).reshape(n, 3),
                                        (c.real @ mean[:, 3:].ravel()).reshape(n, 3)))
            coeff = gradient.copy()
            coeff[:, 3:] -= aniso.MUB_CM*self.field_t
            next_mean = np.empty_like(mean)
            gaps, tx, tm = [], [], []
            energy = 0.
            for j, (model, op, h) in enumerate(zip(self.models, self._ops, coeff, strict=True)):
                ham = np.diag(model.energies_cm)+np.einsum('a,aij->ij', h, op)
                levels, u = np.linalg.eigh(ham)
                if levels[1]-levels[0] <= self.threshold_cm:
                    raise ValueError('unresolved local ground state, check order and field')
                amplitudes = u[:, 0].conj() @ op @ u
                next_mean[j] = amplitudes[:, 0].real
                tx.append(amplitudes[:3, 1:])
                tm.append(amplitudes[3:, 1:])
                gaps.extend(levels[1:]-levels[0])
                energy += levels[0]
            error = np.max(abs(next_mean-mean))
            if error <= tol:
                break
            mean += mixing*(next_mean-mean)
        else:
            raise RuntimeError('product ground-state iteration failed to converge')
        self.residual = float(error)
        self.iterations = cycle
        self.exchange_mean = next_mean[:, :3]
        self.moment_mu_b = next_mean[:, 3:]
        self.product_energy_cm = float(energy-.5*np.sum(mean*gradient))
        self.local_gaps_cm = np.asarray(gaps)
        a, b = block_diag(*tx), block_diag(*tm)
        self._x = np.hstack((a, a.conj()))
        self._m = np.hstack((b, b.conj()))

    def harmonic_cm(self, q_rlu):
        """Hermitian Nambu Hamiltonian acting on (a_q, a^dagger_-q)."""
        x, c = self._kernels(_qpoint(q_rlu))
        return (np.diag(np.tile(self.local_gaps_cm, 2))+self._x.conj().T @ x @ self._x
                +self._m.conj().T @ c @ self._m)

    def modes(self, q_rlu):
        """Bosonic normal modes at q. Reject negative energy curvature."""
        q = _qpoint(q_rlu)
        w, v, floor = _bogoliubov(self.harmonic_cm(q), self.threshold_cm)
        moments = (self._m @ v).T.reshape(len(w), self.lattice.nsites, 3)
        return Modes(q, w, v, moments, floor)

    def neutron(self, q_rlu, temperature=0., *, form_factors=1., group_cm=1.e-8):
        """Single-crystal, one-boson neutron weights at the full momentum Q.

        Use reciprocal lattice units for Q = k_in - k_out and positive
        transfer for neutron energy loss. The state and dispersion stay
        fixed at zero temperature. Temperature sets Bose factors only.
        """
        q = _real(q_rlu, 'momentum transfer')
        if q.shape != (3,) or not np.any(q):
            raise ValueError('give a nonzero reciprocal three-vector')
        t = _scalar(temperature, 'temperature', zero=True)
        tol = _scalar(group_cm, 'group tolerance', zero=True)
        lab = 2*np.pi*np.linalg.solve(self.lattice.cell.matrix_angstrom.T, q)
        length = np.linalg.norm(lab)
        axis = lab/length
        transverse = np.eye(3)-np.outer(axis, axis)
        factor = _factors(form_factors, np.array([length]), self.lattice.nsites)[0]
        phase = factor*np.exp(-2j*np.pi*(self.lattice.fractional @ q))
        groups = []
        for sign in ([1, -1] if t else [1]):
            modes = self.modes(sign*q)
            if modes.zero_count:
                raise ValueError('zero or unresolved spin wave, choose a different Q or a gapped model')
            freq = modes.energies_cm
            mu = modes.moments_mu_b
            amp = np.einsum('j,mja->ma', phase, mu if sign == 1 else mu.conj()) @ transverse
            with np.errstate(over='ignore'):
                bose = 1./np.expm1(freq/(aniso.KB_CM*t)) if t else np.zeros_like(freq)
            weight = bose+(sign == 1)
            first = 0
            while first < len(freq):
                end = np.searchsorted(freq, freq[first]+tol, side='right')
                sl = slice(first, end)
                tensor = (amp[sl].T*weight[sl]) @ amp[sl].conj()
                groups.append((sign*freq[sl].mean(), end-first, tensor))
                first = end
        groups.sort(key=lambda row: row[0])
        energies, sizes, tensors = zip(*groups, strict=True)
        return WaveLines(q, lab, np.array(energies), np.array(sizes), np.array(tensors))
