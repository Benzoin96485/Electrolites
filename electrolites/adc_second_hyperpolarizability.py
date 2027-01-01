"""Cubic electric response in the complete active ADC(2) singlet space.

See docs/M3_ADC_SECOND_HYPERPOLARIZABILITY.md for the 24 time orderings,
normalization correction, tensor convention and independent comparisons.
"""
from dataclasses import dataclass
from itertools import permutations

import numpy as np
from pyscf import lib

from . import _adc_ee_dipole, adc_cvs_resolvent as cvs, adc_hyperpolarizability as hp
from . import adc_polarizability as ap, adc_two_photon as tpa
from ._population import host

__all__ = ['run', 'Response']

_ORDERS = tuple(permutations(range(4)))


@dataclass
class Response:
    """Ordered four-dipole tensors in atomic units on the host.

    connected and normalization have axes [point, order, a, b, c, d].
    The output polarization is a. The inputs b, c, d follow the columns
    of freq. Each term has been transposed to this fixed output layout.
    """
    freq: np.ndarray
    connected: np.ndarray
    normalization: np.ndarray
    shifts: np.ndarray
    residual: np.ndarray
    dipole: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def gamma(self):
        """Second hyperpolarizability with the normalization terms removed."""
        return self.connected.sum(axis=1)-self.normalization.sum(axis=1)

    @property
    def average(self):
        """Isotropic parallel component for each frequency triple."""
        g = self.gamma
        return sum(np.einsum(s, g) for s in ('niijj->n', 'nijij->n', 'nijji->n'))/15.


def _frequencies(freq):
    raw = np.asarray(freq)
    if raw.ndim == 1:
        raw = raw[None]
    if (raw.ndim != 2 or raw.shape[1] != 3 or not len(raw) or raw.dtype.kind not in 'iufc'
            or not np.isfinite(raw).all()):
        raise ValueError('supply a finite frequency triple or an array of triples in hartree')
    given = raw.astype(complex)
    z = np.column_stack((-given.sum(axis=1), given))
    shifts = np.stack([np.stack((-z[:, i], z[:, k]+z[:, last], z[:, last], -z[:, k]), axis=1)
                       for i, _, k, last in _ORDERS], axis=1)
    if not np.isfinite(shifts).all():
        raise ValueError('frequency sum exceeds numerical range')
    return given, shifts


def _metric(system, columns):
    """Dual rows for a bilinear contraction, without complex conjugation."""
    ns = len(system.singles)
    out = columns.copy()
    d = out[:, ns:].reshape((len(out),)+system.es.t2[0].shape)
    d -= .5*d.swapaxes(3, 4)
    return out


def _middle(system, xp, shift, left, right):
    """One elimination for all ordered pairs at the same middle shift."""
    o, v = system.es._nocc, system.es._nvir
    n = o*v
    # _shifted contracts equal-width blocks with a Hermitian adjoint.
    # Pre-conjugate the left columns to obtain an analytic transpose.
    width = 9*max(len(left), len(right))
    rows = xp.zeros((2*width, n+n*n), dtype=complex)
    for offset, columns in ((0, right), (width, left)):
        for k, value in enumerate(columns):
            tile = value.reshape(9, -1)
            rows[offset+9*k:offset+9*(k+1)] = tile.conj() if offset else tile
    d = rows[:, n:].T.reshape(o, o, v, v, -1)
    tiles = (row[:5] for row in ap._rows(system.es, system.eris, d, system.block_size))
    result, error = cvs._schur(system.a, rows[:, :n].T, tiles, [shift], width)
    return result[0, 1], error[0]


def _ordered(system, operator, shifts):
    xp = operator.xp
    outer = np.unique(hp._upper(shifts[:, [0, 2, 3]]))
    middle = np.unique(shifts[:, 1])
    vectors, inserted, linear, errors = {}, {}, {}, {}
    for a, b in lib.prange(0, len(outer), system.batch_size):
        z = outer[a:b]
        tensor, residual, solution = system.solve(z)
        raw = tpa._recover(system, z, solution)
        for k, f in enumerate(z):
            vectors[f] = raw[k]
            inserted[f] = operator.apply(raw[k])
            linear[f] = tensor[k, 0]
            errors[f] = errors[f.conjugate()] = residual[k]

    def get(table, z):
        return table[z] if z.imag >= 0. else table[z.conjugate()].conj()

    shape = (len(shifts), 3, 3, 3, 3)
    connected, normalization = np.empty(shape, complex), np.empty(shape, complex)
    residual = np.empty(shifts.shape)
    products = {}
    for v in middle:
        ids = np.flatnonzero(shifts[:, 1] == v)
        left = list(np.unique(shifts[ids, 0]))
        right = list(np.unique(shifts[ids, 2]))
        raw, error = _middle(system, xp, v, [get(inserted, z) for z in left],
                             [get(inserted, z) for z in right])
        for k in ids:
            u, _, w, s = shifts[k]
            i, j = 9*left.index(u), 9*right.index(w)
            # Source order is outer then inner on both sides, i.e. a b d c.
            value = raw[i:i+9, j:j+9].reshape(3, 3, 3, 3).swapaxes(2, 3)
            axes = np.argsort(_ORDERS[k])
            connected[k] = value.transpose(axes)
            if (s, w) not in products:
                gram = _metric(system, get(vectors, s))
                products[s, w] = host(gram @ get(vectors, w).T)
                products[w, s] = products[s, w].T
            extra = np.einsum('ab,cd->abcd', get(linear, u), products[s, w])
            normalization[k] = extra.transpose(axes)
            residual[k] = errors[u], error, errors[w], errors[s]
    return connected, normalization, residual, (len(outer), len(middle))


def run(mf, freq=(0., 0., 0.), *, origin='charge', frozen=None, auxbasis=None,
        gpu=False, block_size=16, batch_size=4, max_memory=None):
    """Second hyperpolarizability for the signed frequencies (-u-v-w, u, v, w).

    Use a real canonical RHF reference. freq accepts one triple or a list
    of triples, real or complex in hartree. Complex inputs specify analytic
    continuation of the external frequencies. The output is always minus
    their sum. Real one- and two-photon poles require detuning. frozen
    and auxbasis choose the ADC space and fit independently of the SCF.
    block_size tiles virtual orbitals and batch_size caps simultaneous
    outer shifts. max_memory controls response workspace in decimal MB.
    """
    if origin is not None and not isinstance(origin, str):
        point = host(origin)
        if point.shape != (3,) or point.dtype.kind not in 'iuf':
            raise ValueError('use a real origin vector in bohr')
    given, shifts = _frequencies(freq)
    all_shifts = np.unique(hp._upper(shifts))
    # At most eight outer triples and their nine-column insertions, two
    # four-block middle source sets, complex conjugates and tile scratch.
    system = ap._system(mf, min(8, len(all_shifts)), gpu=gpu, origin=origin, frozen=frozen,
                        auxbasis=auxbasis, block_size=block_size, batch_size=batch_size,
                        max_memory=max_memory, noutput=len(given), extra_vectors=688,
                        extra_mb=8.e-6*(10800*len(given)+64*mf.mol.nao**2+900*36))
    system.check(all_shifts)
    mu, dipole = hp._operators(system)
    operator = _adc_ee_dipole.Operator(system.es, mu)
    shape = (len(given), len(_ORDERS), 3, 3, 3, 3)
    connected, normalization = np.empty(shape, complex), np.empty(shape, complex)
    residual = np.empty(shifts.shape)
    counts = []
    for i, point in enumerate(shifts):
        connected[i], normalization[i], residual[i], n = _ordered(system, operator, point)
        counts.append(n)
    if not all(np.isfinite(x).all() for x in (dipole, connected, normalization)):
        raise ArithmeticError('nonfinite ADC dipole or cubic response')
    info = dict(system.info, orders=_ORDERS, solves=tuple(counts))
    return Response(given, connected, normalization, shifts, residual, dipole, info)
