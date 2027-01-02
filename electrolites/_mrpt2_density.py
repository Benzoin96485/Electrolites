"""Common active-space contractions for state-specific multistate PT2 solutions."""

from math import prod
from numbers import Real

import numpy as np
from pyscf import fci

from electrolites import caspt2_gpu as C
from electrolites._qd_density import _mix, _numerator, _overlap
from electrolites.fic_mrci import _Strings


def _check(solver, order, max_memory, roots, valid):
    if order not in ('reference', 'first', 'expanded', 'full'):
        raise ValueError('invalid density order')
    if (isinstance(max_memory, bool) or not isinstance(max_memory, Real)
            or not np.isfinite(max_memory) or max_memory <= 0.):
        raise ValueError('max_memory must be positive and finite')
    pts = solver.pts
    if (len(pts) != len(solver.e_tot) or not pts
            or (isinstance(solver.states, (tuple, list, np.ndarray))
                and tuple(solver.states) != roots)):
        raise ValueError('rerun the multistate solver with the current roots')
    if (not np.allclose(solver.si.T @ solver.si, np.eye(len(pts)), atol=1.e-9, rtol=0.)
            or not np.allclose(solver.heff @ solver.si, solver.si*solver.e_tot, atol=1.e-8, rtol=0.)):
        raise ValueError('expected the Hermitian effective Hamiltonian eigenvectors')
    for p in pts:
        if (not valid(p) or p.mc is not solver.mc or not p.converged
                or tuple(p.nelecas) != tuple(solver.nelecas) or p.xp is not pts[0].xp
                or p.nfrozen != solver.nfrozen):
            raise ValueError('rerun the multistate solver with the current settings')
        if order != 'reference' and p._h_ranges is not None:
            raise ValueError("set h_class='store' and rerun the multistate solver")
    n = pts[0].mo_coeff.shape[1]
    c, a = solver.mc.ncore, solver.mc.ncas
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
        raise MemoryError('multistate density workspace estimate exceeds max_memory')
    return dims


def _frame(first, p, s):
    """Rotate all inactive, active and virtual axes to the first solution."""
    return _align(first.mo_coeff, p.mo_coeff, p.ci, p.nelecas, first.mc.ncore,
                  first.mc.ncas, p.nfrozen, s, same=first is p)


def _align(common, mo, ci, ne, c, a, nfrozen, s, *, same):
    """Map the CAS vector and excitation axes to a common spatial frame."""
    o = c+a
    trans = {}
    for label, sl in [('c', slice(0, c)), ('a', slice(c, o)), ('v', slice(o, None))]:
        left, right = common[:, sl], mo[:, sl]
        u = left.T @ s @ right
        if (not np.allclose(left @ u, right, atol=1.e-9, rtol=0.)
                or not np.allclose(u.T @ u, np.eye(len(u)), atol=1.e-9, rtol=0.)):
            raise ValueError('inactive, active and virtual orbital spaces must match')
        if same:
            u = np.eye(len(u))
        trans[label] = u
    if not same:
        ci = fci.addons.transform_ci_for_orbital_rotation(ci, a, ne, trans['a'].T)
    # Every reference occupies the full core twice. The only columns
    # that can create holes in the ket are its own correlated ones.
    trans['c'] = trans['c'][:, nfrozen:]
    return np.ascontiguousarray(ci), trans


def _rotate_amplitudes(p, trans, raw, norm, *, leading=0):
    _rotate_external(p.xp, trans, raw, leading=leading)
    return raw, norm


def _rotate_external(xp, trans, raw, *, leading=0):
    """Transform each raw spatial pattern in place, preserving any state axes."""
    rotations = {k: xp.asarray(u) for k, u in trans.items()}
    for name, a in raw.items():
        if not a.size:
            continue
        for i, (_, space) in enumerate(C._free(name, ''), start=leading):
            a = xp.moveaxis(xp.tensordot(rotations[space], a, axes=(1, i)), 0, i)
        raw[name] = a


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


def assemble(solver, order, max_memory, roots, valid, amplitudes):
    """Apply a state-specific contraction in the columns' actual reference frame."""
    dims = _check(solver, order, max_memory, roots, valid)
    pts, ne = solver.pts, tuple(solver.nelecas)
    first, m, n = pts[0], len(pts), sum(dims.values())
    s = solver.mol.intor_symmetric('int1e_ovlp')
    corrected = order != 'reference'
    full = order in ('expanded', 'full')
    cis, amps, norms = [], [], []
    for p in pts:
        v, trans = _frame(first, p, s)
        cis.append(v)
        if corrected:
            amp, norm = _rotate_amplitudes(p, trans, *amplitudes(p))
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
    return _mix(solver, order, zero, d, gram, nf=0)
