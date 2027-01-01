"""Electric first hyperpolarizability in the full singlet ADC(2) space.

See docs/M3_ADC_HYPERPOLARIZABILITY.md for the six time orderings,
per-leg damping, sign convention and independent reference values.
"""
from dataclasses import dataclass
from itertools import permutations
from numbers import Real

import numpy as np
from pyscf import lib

from . import _adc_esa as esa, adc_polarizability as ap, adc_population, adc_two_photon as tpa
from ._cc_spectrum import _pairs
from ._population import array_module, host

__all__ = ['run', 'Response']

_ORDERS = tuple(permutations(range(3)))


@dataclass
class Response:
    """Host arrays in atomic units. Axis 0 indexes the input frequency pairs.

    terms[:, k] is the contribution of metadata['orders'][k], transposed
    back to the common output, first input, second input Cartesian order.
    shifts[:, k] and residual[:, k] have one entry per propagator.
    """
    frequency: np.ndarray
    damping: float
    terms: np.ndarray
    shifts: np.ndarray
    residual: np.ndarray
    dipole: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def beta(self):
        """Electric beta(-u-v;u,v), shape (npairs, 3, 3, 3)."""
        return self.terms.sum(axis=1)

    @property
    def vector(self):
        """Sum the three single traces and divide by five."""
        b = self.beta
        return (np.einsum('nijj->ni', b)+np.einsum('njij->ni', b)
                + np.einsum('njji->ni', b))/5.

    @property
    def parallel(self):
        """Projection onto the fixed-orbital MP2 permanent dipole."""
        norm = np.linalg.norm(self.dipole)
        if norm < 1.e-9:
            raise ValueError('a nonzero permanent dipole is required for the parallel projection')
        return self.vector @ (self.dipole/norm)


def _operators(system):
    xp = array_module(system.a)
    es, point = system.es, system.info['origin']
    with es.mol.with_common_orig(point):
        ao = -xp.asarray(es.mol.intor_symmetric('int1e_r', comp=3))
    c = xp.asarray(es.mo_coeff)
    mu = c.T @ ao @ c
    # Only the permanent dipole includes nuclear and frozen contributions.
    ground = es.mol.atom_charges() @ (es.mol.atom_coords()-point)
    ground += 2.*host(xp.einsum('aij,ij->a', mu, adc_population._reference(es, xp)))
    frozen = [i for i in system.info['frozen'] if i < es.mol.nelec[0]]
    if frozen:
        core = xp.asarray(es.mo_coeff_hf)[:, frozen]
        ground += 2.*host((core.T @ ao @ core).trace(axis1=1, axis2=2))
    return mu, ground


class _Kernel:
    """Intermediate-state dipole between two complex response vectors."""

    def __init__(self, system):
        self.system = system
        self.xp = xp = array_module(system.a)
        es = system.es
        self.mu, self.dipole = _operators(system)
        self.s = (xp.asarray(es.t1[0]),)*2
        self.t = esa._lift(xp.asarray(es.t2[0]))
        self.metric = esa._doubles(self.t, self.t)
        self.shapes = tuple(u.shape for u in self.s)

    def _root(self, v):
        u, d = esa._unpack(v, self.shapes, True, self.xp)
        return esa._root(u, d, self.t, self.metric, self.xp)

    def sandwich(self, left, right):
        # Both sources use +r, so the middle physical dipole -r sets
        # the sign. This is a bilinear contraction, even at complex shifts.
        xp = self.xp
        l = [self._root(v) for v in left]
        r = [self._root(v) for v in right]
        result = xp.empty((3, 3, 3), dtype=complex)
        for i, first in enumerate(l):
            for k, last in enumerate(r):
                a, b = esa._pair(first, last, self.t, self.s, xp)
                result[i, :, k] = xp.einsum('aij,ij->a', self.mu, a+b)
        return host(result)

    def ordered(self, shifts):
        # Reuse a conjugate solve on the real electronic Hamiltonian.
        unique = np.unique(_upper(shifts))
        columns, errors = {}, {}
        for a, b in lib.prange(0, len(unique), self.system.batch_size):
            z = unique[a:b]
            _, err, x = self.system.solve(z)
            vectors = tpa._recover(self.system, z, x)
            for f, v, e in zip(z, vectors, err, strict=True):
                columns[f] = v
                errors[f] = errors[f.conjugate()] = e

        def get(z):
            return columns[z] if z.imag >= 0. else columns[z.conjugate()].conj()

        cache = {}
        terms = []
        for order, (u, v) in zip(_ORDERS, shifts, strict=True):
            if (u, v) not in cache:
                t = self.sandwich(get(u), get(v))
                # The middle electric-dipole operator is symmetric.
                cache[u, v] = t
                cache[v, u] = t.transpose(2, 1, 0)
                cache[u.conjugate(), v.conjugate()] = t.conj()
                cache[v.conjugate(), u.conjugate()] = t.conj().transpose(2, 1, 0)
            terms.append(cache[u, v].transpose(np.argsort(order)))
        return terms, [[errors[u], errors[v]] for u, v in shifts], len(unique)


def _upper(z):
    return np.where(z.imag < 0., z.conj(), z)


def run(mf, freq=(0., 0.), *, damping=0., origin='charge', frozen=None,
        auxbasis=None, gpu=False, block_size=16, batch_size=4, max_memory=None):
    """Full singlet EE-ADC(2) electric quadratic response for a canonical RHF reference.

    Give one pair (u, v) or a list of pairs in hartree. Real pairs accept
    a common nonnegative damping in hartree per denominator. For analytic
    continuation specify complex u and v directly and leave damping at
    zero. The output leg always precedes the two input legs. frozen and
    auxbasis select the ADC space independently of the SCF fit. block_size
    tiles the virtual index. batch_size limits simultaneous Schur solves.
    max_memory bounds estimated response workspace in decimal MB.
    """
    raw, triples = _pairs(freq)
    if (isinstance(damping, bool) or not isinstance(damping, Real)
            or not np.isfinite(damping) or damping < 0.):
        raise ValueError('use finite nonnegative damping in hartree')
    if damping and np.any(raw.imag):
        raise ValueError('choose complex input frequencies or per-leg damping')
    z = np.array(triples)
    z += 1j*damping*np.array([-1., 1., 1.])
    shifts = np.stack([np.stack((-z[:, i], z[:, k]), axis=1)
                       for i, _, k in _ORDERS], axis=1)
    all_shifts = np.unique(_upper(shifts))
    # At most six three-column solutions and two sets of spin-expanded
    # blocks reside together. Only ordered tensors persist across pairs.
    system = ap._system(mf, min(6, len(all_shifts)), gpu=gpu, origin=origin, frozen=frozen,
                        auxbasis=auxbasis, block_size=block_size, batch_size=batch_size,
                        max_memory=max_memory, noutput=len(triples), extra_vectors=168,
                        extra_mb=8.e-6*(384*len(z)+48*mf.mol.nao**2))
    system.check(all_shifts)
    kernel = _Kernel(system)
    terms = np.empty((len(z), 6, 3, 3, 3), dtype=complex)
    residual = np.empty(shifts.shape)
    counts = []
    for k, pair in enumerate(shifts):
        terms[k], residual[k], n = kernel.ordered(pair)
        counts.append(n)
    if not np.isfinite(terms).all() or not np.isfinite(kernel.dipole).all():
        raise ArithmeticError('nonfinite ADC dipole or first hyperpolarizability')
    info = dict(system.info, orders=_ORDERS, solves=tuple(counts))
    return Response(raw.reshape(-1, 2).copy(), float(damping), terms, shifts, residual,
                    kernel.dipole, info)
