"""Spin-free XMS-CASPT2 densities for the joint MS-MR contraction."""

from itertools import product
from math import prod
from numbers import Real

import numpy as np

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_sym as M
from electrolites._population import host
from electrolites._qd_density import _mix
from electrolites.fic_mrci import _density_terms, _Strings
from electrolites.mrpt2_multistate import _MSMR

# Target roots I,J are free throughout. Source references A,B in
# E_P |A> and E_Q |B> are summed against the active transition strings.
_I, _J, _A, _B = [(name, 's') for name in ('#I', '#J', '#A', '#B')]


def _check(ms, order, max_memory):
    if len(ms.pts) != 1 or type(ms.pts[0]) is not _MSMR:
        raise ValueError('rerun XMS-CASPT2 with the MS-MR contraction')
    p = ms.pts[0]
    roots, settings = ms._density_input
    m = len(roots)
    if (not ms.xms or ms.h0 != 'fock' or ms.zeta is not None
            or not p.converged or p.mc is not ms.mc or p.nfrozen != ms.nfrozen
            or p._nstates != m or len(p.ci_ms) != m or len(ms.e_tot) != m
            or p._transition_settings() != settings
            or (isinstance(ms.states, (tuple, list, np.ndarray)) and tuple(ms.states) != roots)):
        raise ValueError('rerun XMS-CASPT2 with the current MS-MR settings')
    if p.ipea:
        raise NotImplementedError('MS-MR densities require zero IPEA shift')
    if order not in ('reference', 'first', 'expanded', 'full'):
        raise ValueError('invalid density order')
    if order != 'reference' and p._h_ranges is not None:
        raise ValueError("set h_class='store' and rerun MS-MR for corrected densities")
    if (not np.allclose(ms.si.T @ ms.si, np.eye(m), atol=1.e-9, rtol=0.)
            or not np.allclose(ms.heff @ ms.si, ms.si*ms.e_tot, atol=1.e-8, rtol=0.)):
        raise ValueError('expected Hermitian XMS eigenvectors')
    if (isinstance(max_memory, bool) or not isinstance(max_memory, Real)
            or not np.isfinite(max_memory) or max_memory <= 0.):
        raise ValueError('max_memory must be positive and finite')
    n, a = p.mo_coeff.shape[1], p.mc.ncas
    words = 8*m*m*n*n
    if order != 'reference':
        words += 4*m*m*sum(prod(C._shape(k, p._data.dims)) for k in p._V)
    if order in ('expanded', 'full'):
        words += (3*m*m+4)*a**8 + 8*p.ci.size*a**4
    if 8.e-6*words >= max_memory:
        raise MemoryError('MS-MR density workspace estimate exceeds max_memory')
    return p


def _fourth(cis, n, ne, xp):
    """Ordered four-generator matrices between all rotated CAS references."""
    m = len(cis)
    out = xp.empty((m, m)+(n,)*8)
    for a, bra in enumerate(cis):
        left = _Strings(bra, None, None, n, ne, np)
        for b in range(a, m):
            right = left if b == a else _Strings(cis[b], None, None, n, ne, np, bra=left)
            out[a, b] = xp.asarray(right(('E',)*4))
            if b != a:
                out[b, a] = out[a, b].T
            del right
    return out


def _raw(p):
    """Map the common orthonormal basis to t[target, source, excitation]."""
    m = p._nstates
    raw = p._raw_zero_ms(skip_h=False)
    for s, x in zip(p._subs, p.amplitudes_ms, strict=True):
        p._uscatter(raw, s, p.xp.matmul(s.W, x))
    return {k: x.reshape((m, m)+C._shape(k, p._data.dims)) for k, x in raw.items()
            if x.size}


def _contract(data, raw, *, linear=False, other=None, operator=_density_terms):
    """Sum both source axes, including crossed amplitude products."""
    xp, dims = data.xp, data.dims
    m, n = dims['s'], sum(dims[k] for k in 'cav')
    # The reference part of target I has one source, A=I.
    bra = {'0': xp.eye(m), **raw}
    # Spin tensors can have a different number of sources and targets
    # on the right. Their scalar metric is computed separately.
    if other is None:
        ket, jroot, bsource = bra, _J, _B
        gram = xp.zeros((m, m))
    else:
        ket = {'0': xp.eye(dims['r']), **other}
        jroot, bsource = ('#J', 'r'), ('#B', 'r')
        gram = None
    dm = xp.zeros((m, dims[jroot[1]], n, n))
    for p, q in product(bra, ket):
        left = [_I, _A] if p == '0' else [_I, _A]+C._free(p, 'b')
        right = [jroot, bsource] if q == '0' else [jroot, bsource]+C._free(q, 'k')
        args = [(left, bra[p]), (right, ket[q])]
        if p != '0' and q != '0':
            if gram is not None:
                M.contract_terms(C._overlap_terms(p, q), [_I, jroot], data, args,
                                 gram, pair=(_A, bsource))
            if linear:
                continue
        for s, t in product('cav', repeat=2):
            if not dims[s] or not dims[t]:
                continue
            op = operator(p, q, s, t)
            if op:
                i, j = data.off[s], data.off[t]
                block = dm[:, :, i:i+dims[s], j:j+dims[t]]
                M.contract_terms(op, [_I, jroot, ('x', s), ('y', t)], data, args,
                                 block, pair=(_A, bsource))
    return host(dm), host(gram) if gram is not None else None


def _moments(p, order):
    """Unmixed scalar numerators and metric in the correlated MO frame."""
    m, nc, na = p._nstates, p._data.dims['c'], p.mc.ncas
    n = p.mo_coeff.shape[1]-p.nfrozen
    active = slice(nc, nc+na)
    data = p._pairs
    if not np.allclose(host(data.string(())), np.eye(m), atol=1.e-9, rtol=0.):
        raise ValueError('expected orthonormal MS-MR reference vectors')
    zero = np.zeros((m, m, n, n))
    zero[:, :, active, active] = host(data.string(('E',)))
    for i in range(m):
        zero[i, i, range(nc), range(nc)] = 2.
    d = gram = None
    if order != 'reference':
        if order != 'first':
            strings = data.strings.copy()
            strings[('E',)*4] = _fourth(p.ci_ms, na, p.nelecas, p.xp)
            data = data.transition(strings)
        d, gram = _contract(data, _raw(p), linear=order == 'first')
        # The union basis is orthonormal. Independently verify all
        # cross-state norms without the ordered transition strings.
        check = p.xp.zeros((m, m))
        for x in p.amplitudes_ms:
            a = x.reshape(m, -1)
            check += a @ a.T
        if (not np.allclose(gram, host(check), atol=2.e-9, rtol=1.e-7)
                or not np.allclose(np.diag(gram), p.norm_ms, atol=2.e-9, rtol=1.e-7)):
            raise ArithmeticError('MS-MR overlap disagrees with the joint metric')
    return zero, d, gram


def state_densities(ms, order, max_memory):
    p = _check(ms, order, max_memory)
    return _mix(ms, order, *_moments(p, order), p.nfrozen)
