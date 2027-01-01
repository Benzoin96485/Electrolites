"""Effective S_- S_+ through ADC(2), in occupied/virtual spin orbitals.

Generate Wick contractions of the two ladder operators between columns
of the anti-Hermitian MP transformation. Only the short operator strings
are enumerated. All electronic contractions use the solver backend.
"""
from collections import defaultdict
from copy import copy
from functools import lru_cache
from itertools import product
from math import factorial
from string import ascii_lowercase

import numpy as np

from ._mr_eom_spatial import _path
from ._uadc_response import unpack


def _excitation(label, shape, adjoint):
    """Tensor indices ijab, operator a† b† j i. Holes create quasiparticles."""
    n = shape.count('o')
    slots = (*range(n, len(shape)), *reversed(range(n)))
    order = tuple((k, False) for k in reversed(slots)) if adjoint else tuple((k, True) for k in slots)
    return label, shape, order, 1./(factorial(n)*factorial(len(shape)-n))


def _ladder(label, p, q):
    """The one-body spin flip a†_p a_q has zero occupied trace."""
    return label+p+q, p+q, ((0, p == 'v'), (1, q == 'o')), 1.


def _equation(edges, factors):
    """Canonical edge names and sign for antisymmetric pairs of like axes."""
    def axis(i, j):
        name, shape = factors[i][:2]
        # The two indices of a spin ladder remain distinct.
        return j if name[0] in 'mp' else shape[j]

    ordered = sorted(edges, key=lambda e: (e[0], axis(*e[:2]), e[2], axis(*e[2:])))
    labels = [['']*len(f[1]) for f in factors]
    for letter, (i, j, a, b) in zip(ascii_lowercase, ordered):
        labels[i][j] = labels[a][b] = letter
    sign = 1
    for (name, shape, *_), row in zip(factors, labels, strict=True):
        if name[0] not in 'mp':
            n = shape.count('o')
            for block in (row[:n], row[n:]):
                if len(block) == 2 and block[0] > block[1]:
                    sign *= -1
            row[:] = sorted(row[:n])+sorted(row[n:])
        if name[0] in 'LR':
            row.append('X' if name[0] == 'L' else 'Y')
    return ','.join(''.join(row) for row in labels)+'->XY', sign


def _pairings(factors):
    """Pair the left annihilator with each later creator in the same space."""
    ops = tuple((i, k, shape[k], creation)
                for i, (_, shape, order, _) in enumerate(factors) for k, creation in order)
    if any(sum(1 if new else -1 for _, _, space, new in ops if space == target)
           for target in 'ov'):
        return

    def visit(slots, edges, sign):
        if not slots:
            equation, parity = _equation(edges, factors)
            yield equation, sign*parity
            return
        i, j, space, creation = slots[0]
        if creation:
            return
        for k, (a, b, target, new) in enumerate(slots[1:], start=1):
            # Within a spin ladder a contraction is a trace of a
            # spin-changing operator in a spin-diagonal determinant.
            if i != a and new and space == target:
                yield from visit(slots[1:k]+slots[k+1:], (*edges, (i, j, a, b)), sign*(-1)**(k-1))

    yield from visit(ops, (), np.prod([f[3] for f in factors]))


@lru_cache(maxsize=3)
def _kernels(primary):
    """Expand exp(-A) K exp(A) at orders 2/1/0 in the 11/12/22 blocks."""
    def state(label, rank):
        shape = primary if rank == 1 else 'o'+primary+'v'
        return _excitation(label+str(rank), shape, label == 'L')

    terms = defaultdict(float)

    def add(order, weight, *factors):
        names = tuple(f[0] for f in factors)
        for equation, sign in _pairings(factors):
            terms[order, names, equation] += weight*sign

    t = _excitation('t', 'oovv', False)
    td = _excitation('t', 'oovv', True)
    for p, q, r, s in product('ov', repeat=4):
        op = (_ladder('m', p, q), _ladder('p', r, s))
        left, right = state('L', 1), state('R', 1)
        # Each term is added together with its transpose during evaluation.
        for i, j in product((1, 2), repeat=2):
            x, y = state('L', i), state('R', j)
            add(0, .5, x, *op, y)
            if i+j <= 3:
                add(1, 1., x, *op, t, y)
                add(1, -1., x, *op, td, y)
        for name, shape in (('u', 'ov'), ('v', 'oovv')):
            add(2, 1., left, *op, _excitation(name, shape, False), right)
            add(2, -1., left, *op, _excitation(name, shape, True), right)
        # T† annihilates a primary state. T² adds four pairs, more
        # than the two spin ladders can remove. The surviving terms
        # are T† K T and the anticommutator of T† T with K.
        add(2, .5, left, td, *op, t, right)
        add(2, -.5, left, *op, td, t, right)
    return tuple((*key, weight) for key, weight in terms.items() if weight)


def _contract(data, primary, xp):
    """Use the bounded binary path planner shared with MR-EOM."""
    result = [0., 0., 0.]
    limit = max(a.size for a in data.values())
    for order, names, equation, weight in _kernels(primary):
        operands = [data[name] for name in names]
        labels = tuple(equation.split('->')[0].split(','))
        path = _path(labels, tuple(a.shape for a in operands), limit)
        result[order] += weight*xp.einsum(equation, *operands, optimize=path)
    return tuple(value+value.T for value in result)


def charged_amplitudes(adc, xp):
    """Supply the second-order doubles absent from charged ADC(2) moments.

    Build the same MP amplitudes as for the EE property on a private
    context. No additional eigenvectors or transition moments are used.
    """
    from . import _uadc_ee

    es = adc._adc_es
    work = copy(adc if xp is np else es)
    work.method_type = 'ee'
    if xp is np:
        from pyscf.adc import uadc_ao2mo
        # The original PySCF transform may close over the charged
        # solver. Bind the chosen integral representation to work.
        if work.with_df is not None:
            transform = uadc_ao2mo.transform_integrals_df
        else:
            transform = getattr(work.transform_integrals, '__func__',
                                uadc_ao2mo.transform_integrals_outcore)
        eris = transform(work)
        compute = _uadc_ee.amplitudes
    else:
        from .uadc_gpu import _equations, _eris
        eris = _eris(work)
        compute = _equations()[0].compute_amplitudes
    if getattr(adc, 'correlate_core', True):
        t1, t2, _ = compute(work, eris)
    else:
        t1, t2, _ = _uadc_ee.masked_amplitudes(work, eris, adc._core_masks, compute, xp)
    for actual, stored in ((t1[0], es.t1[0]), (t2[0], es.t2[0])):
        for x, y in zip(actual, stored, strict=True):
            if not xp.allclose(x[:], y[:], atol=1.e-10, rtol=0.):
                raise ValueError('charged spin amplitudes disagree with the ADC solve')
    return t1, t2


class Space:
    """Restore all original occupied and virtual indices in each spin."""

    def __init__(self, adc, xp):
        self.xp = xp
        self.es = es = adc._adc_es
        na, nb = map(int, adc._scf.nelec)
        ca, cb = es.mo_coeff_hf
        overlap = xp.asarray(es.mol.intor_symmetric('int1e_ovlp'))
        for c, original in zip((ca, cb), adc._scf.mo_coeff, strict=True):
            if (c.shape != overlap.shape or not xp.array_equal(c, xp.asarray(original))
                    or not xp.allclose(c.T @ overlap @ c, xp.eye(len(c)), atol=1.e-7, rtol=0.)):
                raise ValueError('use unchanged complete orthonormal UHF orbitals')
        self.occ, self.vir = na+nb, len(ca)+len(cb)-na-nb
        self.ms = (na-nb)/2.
        alpha, beta = adc.get_frozen_mask()
        self.h = (xp.flatnonzero(xp.asarray(alpha[:na])), na+xp.flatnonzero(xp.asarray(beta[:nb])))
        self.p = (xp.flatnonzero(xp.asarray(alpha[na:])),
                  len(ca)-na+xp.flatnonzero(xp.asarray(beta[nb:])))
        coeff = {'o': (ca[:, :na], cb[:, :nb]), 'v': (ca[:, na:], cb[:, nb:])}
        self.data = {}
        for j, k in product('ov', repeat=2):
            alpha_j, beta_j = coeff[j]
            alpha_k, beta_k = coeff[k]
            block = alpha_j.T @ overlap @ beta_k
            if j == k == 'o':
                self.reference = self.ms**2 + .5*(na+nb) - float(xp.sum(block**2))
            # Only alpha rows and beta columns contribute to S_+.
            plus = xp.zeros((alpha_j.shape[1]+beta_j.shape[1], alpha_k.shape[1]+beta_k.shape[1]))
            plus[:alpha_j.shape[1], alpha_k.shape[1]:] = block
            self.data['p'+j+k], self.data['m'+k+j] = plus, plus.T

    def _one(self, arrays):
        result = self.xp.zeros((self.occ, self.vir))
        for s in range(2):
            result[self.xp.ix_(self.h[s], self.p[s])] = arrays[s][:]
        return result

    def _two(self, arrays):
        xp = self.xp
        result = xp.zeros((self.occ, self.occ, self.vir, self.vir))
        for (s, t), value in zip(((0, 0), (0, 1), (1, 1)), arrays, strict=True):
            block = value[:]
            i, j, a, b = self.h[s], self.h[t], self.p[s], self.p[t]
            result[xp.ix_(i, j, a, b)] = block
            if s != t:
                result[xp.ix_(j, i, a, b)] = -block.swapaxes(0, 1)
                result[xp.ix_(i, j, b, a)] = -block.swapaxes(2, 3)
                result[xp.ix_(j, i, b, a)] = block.transpose(1, 0, 3, 2)
        return result

    def amplitudes(self, t1, t2):
        if (len(t2) < 2 or t2[1] is None or len(t2[1]) != 3
                or any(block is None for block in t2[1])):
            raise ValueError('the spin operator needs second-order doubles')
        self.data.update(t=self._two(t2[0]), u=self._one(t1[0]), v=self._two(t2[1]))

    def neutral(self, group):
        xp, es = self.xp, self.es
        y = xp.empty((self.occ, self.vir, len(group)))
        d = xp.empty((self.occ, self.occ, self.vir, self.vir, len(group)))
        for k, index in enumerate(group):
            s, r = unpack('ee', es.U[:, index], es._nocc, es._nvir, xp)
            y[..., k] = self._one(s)
            d[..., k] = self._two((r[0, 0], r[0, 1], r[1, 1]))
        data = dict(self.data, L1=y, R1=y, L2=d, R2=d)
        bare, first, second = _contract(data, 'ov', xp)
        bare += xp.eye(len(group))*self.ms*(self.ms+1.)
        return bare, first, second

    def charged(self, group):
        """Restore signed 1h/2h1p or 1p/2p1h tensors and the projected M_s."""
        from .adc_ion_configurations import _blocks

        xp, es = self.xp, self.es
        ea = es.method_type == 'ea'
        width = len(group)
        y = xp.zeros((self.vir if ea else self.occ, width))
        d = xp.zeros((self.occ, len(y), self.vir, width))
        m = xp.zeros((width, width))
        offset = xp.zeros_like(m)
        om = tuple(np.arange(n) for n in es._nocc)
        vm = tuple(np.arange(n) for n in es._nvir)
        main, other = (vm, om) if ea else (om, vm)
        for name, holes, particles, block in _blocks(es.U[:, list(group)], False, main, other, ea):
            h = [self.h[s][xp.asarray(i)] for s, i in holes]
            p = [self.p[s][xp.asarray(i)] for s, i in particles]
            rows = block.reshape(-1, width)
            # Rows of a given channel carry a definite change in M_s.
            # Form both moments before projecting to allow rotations of
            # degenerate alpha and beta poles in the supplied vectors.
            ms = self.ms+(.5 if (name[0] == 'a') == ea else -.5)
            gram = rows.T @ rows
            m += ms*gram
            offset += ms*(ms+1.)*gram
            if not h or not p:
                y[(p or h)[0]] = rows
            elif ea:
                i, a, b = h[0][:, None], p[0][None, :], p[1][None, :]
                d[i, a, b] = block
                d[i, b, a] = -block
            else:
                i, j, a = h[0][:, None], h[1][:, None], p[0][None, :]
                d[i, j, a] = block
                d[j, i, a] = -block
        data = dict(self.data, L1=y, R1=y, L2=d, R2=d)
        bare, first, second = _contract(data, 'v' if ea else 'o', xp)
        return m, bare+offset, first, second
