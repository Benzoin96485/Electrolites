"""GVPT2 vibrational averages in a finite, mixed vibrational state space.

See docs/M3_VIBRATIONAL_RESONANCE.md for the power counting, truncation
diagnostics and restrictions. Electronic properties are real, smooth
functions of dimensionless q in a fixed molecular frame before rotational
averaging.
"""
from functools import cached_property
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import anharmonic as an
from ._anharmonic_states import CM, Transformed, _commutator
from .vibrational_average import _KB, _array, _omega

__all__ = ['Model']


def _symmetric(a, name, order):
    for i in range(order-1):
        if not np.allclose(a, np.swapaxes(a, i, i+1), atol=1e-12, rtol=1e-10):
            raise ValueError(f'{name} must be symmetric in the mode indices')
    return a


def _field(ff, omega):
    m = len(omega)
    if np.any(omega <= an.DEGENERATE):
        raise ValueError('use a minimum with frequencies above 1 cm^-1')
    if 'pairs' in ff and m >= 4:
        pairs = {tuple(sorted(pair)) for pair in ff['pairs']}
        for group in combinations(range(m), 4):
            if pairs.isdisjoint(combinations(group, 2)):
                raise ValueError("missing four-mode quartics, build force_field with pairs='all'")
    cubic = _symmetric(_array(ff.get('cubic'), 'cubic', (m,)*3), 'cubic', 3)
    quartic = _symmetric(_array(ff.get('quartic'), 'quartic', (m,)*4), 'quartic', 4)
    b = _array(ff.get('rotational'), 'rotational')
    if b.ndim != 1 or np.any(b < 0):
        raise ValueError('rotational constants must be a nonnegative vector')
    zeta = _array(ff.get('zeta'), 'zeta', (len(b), m, m))
    if not np.allclose(zeta, -zeta.transpose(0, 2, 1), atol=1e-12, rtol=1e-10):
        raise ValueError('zeta must be antisymmetric in the mode indices')
    return dict(omega=omega, cubic=cubic, quartic=quartic, rotational=b,
                zeta=zeta, watson=_array(ff.get('watson'), 'watson', ()))


def _second_edge(ff, states, q, window):
    """Conservative kinematic test for omitted second-order partners.

    The quartic and Coriolis operators have degree four. In a commutator
    of cubics at least one ladder contraction is required, giving the same
    bound. To increase total occupation a term can create two or four
    quanta, or destroy one occupied quantum and create three.
    """
    if not (np.any(ff['quartic']) or np.any(ff['cubic'])
            or np.any(ff['rotational'][:, None, None]*ff['zeta'])):
        return np.zeros(len(states), bool)
    w = ff['omega']*CM
    width = max(window, 1.)
    total = states.sum(axis=1)
    triples = w[:, None, None]+w[:, None]+w
    candidate = np.array([np.any(abs(x-triples) < width) for x in w])
    two = (2*w.min() < width) | np.any(states[:, candidate], axis=1)
    four = 4*w.min() < width
    return (total > 0) & (((total+2 > q) & two) | ((total+4 > q) & four))


class Model:
    """Prepare a vibrational Hamiltonian once for multiple property averages.

    ff is an anharmonic.force_field with all required quartics. quanta is
    the maximum total occupation in the retained space. Use larger spaces
    to check convergence. window, martin and shift are as in anharmonic.vpt2.
    max_memory in MB screens the estimated basis and matrix workspace.
    energy (cm^-1 above the vacuum) and the columns of vectors follow the
    same order as vpt2, with the ground state prepended at index zero.
    """

    def __init__(self, ff, *, quanta=3, window=200., martin=1., shift=1., max_memory=1024.):
        if isinstance(quanta, bool) or not isinstance(quanta, Integral) or quanta < 1:
            raise ValueError('quanta must be a positive integer')
        q = self.quanta = int(quanta)
        self._budget = an._number(max_memory, 'max_memory')*1e6
        omega = _omega(ff).copy()
        m = len(omega)
        n, size = comb(m+q, q), comb(m+q+3, q+3)
        # Screen combinatorial growth before allocating the q+3 intermediate
        # space, dense effective Hamiltonian or sparse cubic products.
        estimate = 8*(20*n*n + 16*m*size + 32*n*comb(m+2, 3))
        if estimate > self._budget:
            raise MemoryError('estimated GVPT2 workspace exceeds max_memory, reduce quanta')
        data = _field(ff, omega)
        window = an._number(window, 'window')
        shift = an._number(shift, 'shift')
        self.resonances = an.resonances(data, window, martin)
        t = Transformed(data, self.resonances, q, window/CM, shift/CM)
        e, c = an._eigenstates(t)
        self._basis, self._s1 = t.basis, t.s1
        self.harmonic = omega*CM
        self.zpe = (.5*omega.sum()+t.h[0, 0])*CM
        self.states = t.basis.occ[:n].copy()
        self.labels = [an._label(state) for state in self.states]
        self.energy = np.r_[0., e*CM]
        self.vectors = np.eye(n)
        self.vectors[1:, 1:] = c
        self.incomplete = [self.labels[i] for i in t.incomplete]
        # A missing resonant partner can also affect its indirect neighbours.
        # Propagate the flag to the whole connected block, then project onto
        # the returned eigenvectors (which can mix degenerate blocks).
        _, blocks = connected_components(csr_matrix(t.h), directed=False)

        def weight(rows):
            return np.minimum((self.vectors[rows]**2).sum(axis=0), 1.)

        cut = np.isin(blocks, blocks[t.incomplete])
        self.incomplete_weight = weight(cut)
        edge = _second_edge(data, self.states, q, window)
        self.possible_second = [self.labels[i] for i in np.flatnonzero(edge)]
        exposed = cut | np.isin(blocks, blocks[edge])
        self.exposed_weight = weight(exposed)
        self.top_weight = weight(self.states.sum(axis=1) == q)
        self._dipole = None
        if ff.get('has_dipole', False):
            self._dipole = (_array(ff.get('dipole1'), 'dipole1', (m, 3)).copy(),
                            _array(ff.get('dipole2'), 'dipole2', (m, m, 3)).copy())

    def _operators(self):
        """Retained blocks of q, [S1,q] and qq, including outer intermediates."""
        b = self._basis
        for i, x in enumerate(b.qf):
            yield 'linear', (i,), x[:b.nf]
            yield 'mechanical', (i,), _commutator(self._s1, x)
            for j in range(i+1):
                yield 'square', (i, j), b.qq(i, j)[:b.nf]

    @cached_property
    def moments(self):
        """State diagonals of q_i, [S1,q_i] and q_i q_j in the mixed basis."""
        n, m = self.states.shape
        out = dict(linear=np.empty((n, m)), mechanical=np.empty((n, m)),
                   square=np.empty((n, m, m)))
        for key, index, op in self._operators():
            diag = np.einsum('ia,ia->a', self.vectors, op @ self.vectors)
            out[key][(slice(None),)+index] = diag
            if key == 'square':
                out[key][:, index[1], index[0]] = diag
        return out

    def _surface(self, equilibrium, first, second):
        p = _array(equilibrium, 'equilibrium')
        m = len(self.harmonic)
        p1 = _array(first, 'first', (m,)+p.shape)
        p2 = _array(second, 'second', (m, m)+p.shape)
        return p, p1, _symmetric(p2, 'second', 2)

    def matrix(self, equilibrium, first, second, *, basis='mixed'):
        """Return the full observable matrix (state, state, *property_shape).

        basis='product' gives the effective operator before GVPT2 mixing,
        basis='mixed' after mixing. For averages alone use average(), which
        needs no dense observable matrix per tensor component.
        """
        if basis not in ('product', 'mixed'):
            raise ValueError("basis must be 'product' or 'mixed'")
        p, p1, p2 = self._surface(equilibrium, first, second)
        n = len(self.energy)
        if 8*n*n*(2*p.size+3) > self._budget:
            raise MemoryError('property matrix exceeds max_memory, use average()')
        out = np.zeros((n, n)+p.shape)
        for key, index, op in self._operators():
            if key == 'square':
                coeff = (.5 if index[0] == index[1] else 1.)*p2[index]
            else:
                coeff = p1[index]
            if not np.any(coeff):
                continue
            if basis == 'mixed':
                op = self.vectors.T @ (op @ self.vectors)
            elif key != 'mechanical':
                op = op.toarray()
            out += np.multiply.outer(op, coeff)
        out[np.diag_indices(n)] += p
        return out

    def _thermal(self, temperature):
        t = _array(temperature, 'temperature')
        if t.ndim > 1 or np.any(t < 0):
            raise ValueError('expected a nonnegative temperature or vector of temperatures in K')
        if np.any(self.energy[1:] <= 0):
            raise ValueError('nonpositive excitation energy, check the force field and truncation')
        kt = t[..., None]*(_KB*CM)

        def exponent(levels):
            z = np.full(t.shape+levels.shape, -np.inf)
            with np.errstate(over='ignore'):
                return np.divide(-levels, kt, out=z, where=kt > 0)

        # Zero temperature selects just the vacuum. Include all components
        # of a degenerate subspace explicitly with no extra multiplicity.
        z = exponent(self.energy)
        z[..., 0] = 0.
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)

        # tail[j] = Pr(sum_i n_i >= j) for the harmonic ensemble. Adding a
        # geometric occupation with ratio r gives either zero (1-r) or one
        # plus another draw (r). This avoids 1-Z_retained/Z for tiny tails.
        tail = np.zeros(t.shape+(self.quanta+2,))
        tail[..., 0] = 1.
        for x in np.moveaxis(exponent(self.harmonic), -1, 0):
            r = np.exp(x)
            zero = -np.expm1(x)
            for j in range(1, self.quanta+2):
                tail[..., j] = zero*tail[..., j]+r*tail[..., j-1]
        return t, p, np.minimum(1., tail[..., -1])

    def _specified(self, populations):
        p = _array(populations, 'populations')
        if (p.ndim not in (1, 2) or p.shape[-1] != len(self.energy)
                or np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1., atol=1e-12, rtol=0.)):
            raise ValueError('populations must be normalized nonnegative rows over all states')
        order = np.argsort(self.energy)
        tied = np.diff(self.energy[order]) <= 1e-8
        if np.any(abs(np.diff(p[..., order], axis=-1)[..., tied]) > 1e-12):
            raise ValueError('use equal populations within degenerate energy levels')
        return p/p.sum(axis=-1, keepdims=True)

    def ensemble(self, temperature=None, *, populations=None, max_tail=None):
        """Normalized incoherent populations, mean excitation and cut diagnostics.

        Choose either temperature (K, default 0) or explicit population rows.
        max_tail optionally rejects excessive omitted harmonic probability
        or population in blocks with a missing Fermi partner or a possible
        missing second-order partner. The latter test only uses frequencies.
        It cannot establish convergence of the effective Hamiltonian.
        """
        tail = None
        if populations is None:
            temperature, p, tail = self._thermal(0. if temperature is None else temperature)
        else:
            if temperature is not None:
                raise ValueError('choose temperature or populations')
            p = self._specified(populations)
        exposed = np.minimum(1., p @ self.exposed_weight)
        if max_tail is not None:
            limit = an._number(max_tail, 'max_tail')
            if limit > 1:
                raise ValueError('max_tail must be a probability between 0 and 1')
            if np.any(exposed > limit) or (tail is not None and np.any(tail > limit)):
                raise ValueError('truncation exceeds max_tail, increase quanta and check convergence')
        return dict(temperature=temperature, populations=p, mean_excitation=p @ self.energy,
                    harmonic_tail=tail, top_population=np.minimum(1., p @ self.top_weight),
                    incomplete_population=np.minimum(1., p @ self.incomplete_weight),
                    exposed_population=exposed)

    def average(self, equilibrium, first, second, temperature=None, *, populations=None,
                max_tail=None):
        """State and population averages in the units of the input surface.

        first[i] = dP/dq_i and second[i,j] = d²P/(dq_i dq_j) at equilibrium.
        The latter requires both mode indices. Additional axes describe the
        observable. The leading axis of each state_* array includes the
        vacuum at index 0. Pass a temperature vector or a stack of population
        rows to obtain the corresponding leading ensemble axis.
        """
        p, p1, p2 = self._surface(equilibrium, first, second)
        out = self.ensemble(temperature, populations=populations, max_tail=max_tail)
        m = self.moments
        terms = dict(linear=np.tensordot(m['linear'], p1, axes=1),
                     mechanical=np.tensordot(m['mechanical'], p1, axes=1),
                     electrical=.5*np.tensordot(m['square'], p2, axes=2))
        for key, term in terms.items():
            out['state_'+key] = term
            out[key] = np.tensordot(out['populations'], term, axes=1)
        correction = out['linear']+out['mechanical']+out['electrical']
        state_correction = sum(terms.values())
        out.update(equilibrium=p, state_correction=state_correction, state_value=p+state_correction,
                   correction=correction, value=p+correction)
        return out

    def dipole(self, equilibrium, temperature=None, *, populations=None, max_tail=None):
        """Use the field's existing dipole surface and equilibrium dipole in e bohr."""
        if self._dipole is None:
            raise ValueError('the force field has no dipole surface')
        return self.average(_array(equilibrium, 'equilibrium', (3,)), *self._dipole,
                            temperature, populations=populations, max_tail=max_tail)
