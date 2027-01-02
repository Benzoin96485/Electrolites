"""Spin-free transitions and unrelaxed densities on QD-NEVPT2 CAS roots."""

from math import prod
from numbers import Real

import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites import nevpt2_density as N
from electrolites._qd_density import StateDensities, _mix, _numerator, _overlap
from electrolites.fic_mrci import _Strings
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import QDNEVPT2

__all__ = ['StateDensities', 'state_densities']


def _check(qd, order, max_memory):
    if not isinstance(qd, QDNEVPT2) or qd._single_state is not FICNEVPT2:
        raise TypeError('QDNEVPT2 with full CAS vectors is required')
    if not qd.converged:
        raise ValueError('solve and converge QD-NEVPT2 first')
    if order not in ('reference', 'first', 'expanded', 'full'):
        raise ValueError('invalid density order')
    if (isinstance(max_memory, bool) or not isinstance(max_memory, Real)
            or not np.isfinite(max_memory) or max_memory <= 0.):
        raise ValueError('max_memory must be positive and finite')
    pts = qd.pts
    roots = tuple(p.root for p in pts)
    if (len(pts) != len(qd.e_tot) or not pts
            or (qd.contraction, roots) != qd._density_input
            or (isinstance(qd.states, (tuple, list, np.ndarray))
                and tuple(qd.states) != roots)):
        raise ValueError('rerun QD-NEVPT2 with the current contraction and roots')
    if (not np.allclose(qd.si.T @ qd.si, np.eye(len(pts)), atol=1.e-9, rtol=0.)
            or not np.allclose(qd.heff @ qd.si, qd.si*qd.e_tot, atol=1.e-8, rtol=0.)):
        raise ValueError('expected the Hermitian QD-NEVPT2 eigenvectors')
    for p in pts:
        if (type(p) is not FICNEVPT2 or p.mc is not qd.mc or not p.converged
                or tuple(p.nelecas) != tuple(qd.nelecas) or p.xp is not pts[0].xp
                or p.nfrozen != qd.nfrozen or p.core_orbitals != qd.core_orbitals
                or p._transition_input != p._transition_settings()):
            raise ValueError('rerun QD-NEVPT2 with the current settings')
        if order != 'reference' and p._h_ranges is not None:
            raise ValueError("set h_class='store' and rerun QD-NEVPT2")
    n = pts[0].mo_coeff.shape[1]
    c, a = qd.mc.ncore, qd.mc.ncas
    dims = dict(c=c, a=a, v=n-c-a)
    # Full inactive axes include zero amplitudes along frozen directions.
    m, nd = len(pts), pts[0].ci.size
    words = 8*m*m*n*n + (m+4)*nd + 4*n*n
    if m > 1:
        words += 4*sum(k*k for k in pts[0].ci.shape)
    if order != 'reference':
        rank = 3 if order == 'first' else 4
        raw = sum(prod(C._shape(name, dims)) for name in pts[0]._V)
        words += (m+5)*raw + 8*nd*a**4 + 6*a**(2*rank)
    if 8.e-6*words >= max_memory:
        raise MemoryError('QD density workspace estimate exceeds max_memory')
    return dims


def _frame(first, p, s):
    """Rotate all inactive, active and virtual axes to the first solution."""
    c = first.mc.ncore
    o = c+first.mc.ncas
    trans = {}
    for label, sl in [('c', slice(0, c)), ('a', slice(c, o)), ('v', slice(o, None))]:
        left, right = first.mo_coeff[:, sl], p.mo_coeff[:, sl]
        u = left.T @ s @ right
        if (not np.allclose(left @ u, right, atol=1.e-9, rtol=0.)
                or not np.allclose(u.T @ u, np.eye(len(u)), atol=1.e-9, rtol=0.)):
            raise ValueError('inactive, active and virtual orbital spaces must match')
        if first is p:
            u = np.eye(len(u))
        trans[label] = u
    ci = p.ci
    if first is not p:
        ci = fci.addons.transform_ci_for_orbital_rotation(
            ci, first.mc.ncas, p.nelecas, trans['a'].T)
    # Every reference occupies the full core twice. The only columns
    # that can create holes in the ket are its own correlated ones.
    trans['c'] = trans['c'][:, p.nfrozen:]
    return np.ascontiguousarray(ci), trans


def _amplitudes(p, kind, trans):
    raw, norm = N._raw_amplitudes(p, kind)
    xp = p.xp
    rotations = {k: xp.asarray(u) for k, u in trans.items()}
    for name, a in raw.items():
        if not a.size:
            continue
        for i, (_, space) in enumerate(C._free(name, '')):
            a = xp.moveaxis(xp.tensordot(rotations[space], a, axes=(1, i)), 0, i)
        raw[name] = a
    return raw, norm


def _data(dims, xp, ne, bra, ket, same, full):
    """Ordered transition strings in the common active frame."""
    a = dims['a']
    left = _Strings(bra, None, None, a, ne, xp)
    right = left if same else _Strings(ket, None, None, a, ne, xp, bra=left)
    strings = {(): float(same)}
    for k in range(1, 5 if full else 4):
        key = ('E',)*k
        strings[key] = right(key)
    off = dict(c=0, a=dims['c'], v=dims['c']+a)
    return C._Data(dims, off, {}, strings, xp=xp)


def state_densities(qd, order='reference', *, max_memory=2000.):
    """All spin-summed state pairs in the Hermitian QD basis.

    'reference' uses revised CAS coefficients, 'first' adds the linear
    terms, 'expanded' keeps all terms through second order, and 'full'
    applies symmetric orthogonalization to the unnormalized |0>+|1>
    states before QD rotation. The latter three require stored H amplitudes.
    max_memory bounds an estimate of additional working storage in MB.
    """
    dims = _check(qd, order, max_memory)
    pts, ne = qd.pts, tuple(qd.nelecas)
    first, m, n = pts[0], len(pts), sum(dims.values())
    s = qd.mol.intor_symmetric('int1e_ovlp')
    corrected = order != 'reference'
    full = order in ('expanded', 'full')
    cis, amps, norms = [], [], []
    for p in pts:
        v, trans = _frame(first, p, s)
        cis.append(v)
        if corrected:
            amp, norm = _amplitudes(p, qd.contraction, trans)
            amps.append(amp)
            norms.append(norm)
    flat = np.asarray(cis).reshape(m, -1)
    if not np.allclose(flat @ flat.T, np.eye(m), atol=1.e-9, rtol=0.):
        raise ValueError('expected orthonormal CAS roots')
    gram = np.zeros((m, m)) if corrected else None
    zero = np.zeros((m, m, n, n))
    d = np.zeros_like(zero) if corrected else None
    nc, a = dims['c'], dims['a']
    act = slice(nc, nc+a)
    for i, bra in enumerate(cis):
        zero[i, i, range(nc), range(nc)] = 2.
        for j in range(i, m):
            ket = cis[j]
            zero[i, j, act, act] = fci.direct_spin1.trans_rdm1(bra, ket, a, ne).T
            zero[j, i] = zero[i, j].T
            if not corrected:
                continue
            data = _data(dims, first.xp, ne, bra, ket, i == j, full)
            gram[i, j] = gram[j, i] = _overlap(data, amps[i], amps[j])
            if i == j and not np.isclose(gram[i, i], norms[i], atol=2.e-9, rtol=1.e-7):
                raise ArithmeticError('first-order norm disagrees with the metric')
            d[i, j] = _numerator(data, amps[i], amps[j], linear=not full)
            d[j, i] = d[i, j].T
            del data
    # The rectangular core rotations have already restored every pair.
    return _mix(qd, order, zero, d, gram, nf=0)
