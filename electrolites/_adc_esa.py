"""Ordered EE-ADC(2) ISR densities in spin blocks.

We eliminate the explicit triples in the first-order singles correction
by commuting one-body operators through the excitation operator. See
docs/M3_ADC_ESA.md for the derivation and conventions.
"""
from dataclasses import dataclass

import numpy as np


def _block(d, p, q):
    """aa, ab, bb storage. Reversing both pairs gives the ba block."""
    return d[p+q] if p <= q else d[1].transpose(1, 0, 3, 2)


def _singles(left, right):
    return tuple((-v @ u.T, u.T @ v) for u, v in zip(left, right, strict=True))


def _doubles(left, right):
    """Reference-subtracted <L|p^+ q|R> between two 2p2h vectors."""
    def spin(p):
        oo = vv = 0.
        for q in (0, 1):
            a, b = _block(left, p, q), _block(right, p, q)
            weight = .5 if p == q else 1.
            # b_ikab a_jkab and a_ijac b_ijbc. Keep the innermost
            # virtual pair contiguous for batched matrix multiplication.
            i, j, u, v = a.shape
            oo -= weight*(b.reshape(i, j*u*v) @ a.reshape(i, j*u*v).T)
            vv += weight*(a @ b.swapaxes(2, 3)).sum(axis=(0, 1))
        return oo, vv
    return spin(0), spin(1)


def _remove(d, single, xp):
    """Apply the adjoint of a single excitation to a doubles vector."""
    return tuple(sum(xp.einsum('ijab,jb->ia', _block(d, p, q), x)
                     for q, x in enumerate(single)) for p in (0, 1))


def _commute(density, single):
    return tuple(a @ x - x @ b for (a, b), x in zip(density, single, strict=True))


def _overlap(density, single, correction):
    """Connected singles Gram action for the triples map S -> S T."""
    return tuple(x+y for x, y in zip(_commute(density, single), correction, strict=True))


def _adjoint(t, p, q, u, v, pair):
    """Connected E(right)^+ E(left) T, one doubles spin block at a time."""
    w = (u[p][:, None, :, None]*v[q][None, :, None, :]
         + v[p][:, None, :, None]*u[q][None, :, None, :])
    if p == q:
        w = w - w.swapaxes(2, 3)
    i, j, a, b = t.shape
    w += (pair[p][0].T @ t.reshape(i, j*a*b)).reshape(t.shape)
    w += (pair[q][0].T @ t.reshape(i, j, a*b)).reshape(t.shape)
    w -= pair[p][1] @ t
    w -= t @ pair[q][1].T
    return w


@dataclass
class _Root:
    single: tuple
    double: tuple
    removed: tuple
    gram: tuple
    cross: tuple


def _root(u, d, t, metric, xp):
    removed = _remove(t, u, xp)
    gram = _overlap(metric, u, _remove(t, removed, xp))
    return _Root(u, d, removed, gram, _doubles(d, t))


def _pair(left, right, t, s, xp):
    """Two active MO spin matrices, bilinear in the supplied bra and ket.

    Supply conjugated coefficients for a complex physical bra. Frequency
    response uses the analytic transpose and passes both sides unchanged.
    """
    ss = _singles(left.single, right.single)
    dd = _doubles(left.double, right.double)
    # The first-order triples map is contracted against itself, with
    # symmetric orthogonalization of the singles in the full space.
    w = tuple(_adjoint(block, p, q, left.single, right.removed, ss)
              for block, (p, q) in zip(t, ((0, 0), (0, 1), (1, 1)), strict=True))
    tr = _doubles(w, t)
    a = _singles(left.gram, right.single)
    b = _singles(left.single, right.gram)

    def ov(left, right, direct, reverse, pair):
        mixed = _overlap(left.cross, right.single, _remove(t, reverse, xp))
        mp = _commute(pair, s)
        return tuple(x+y+z for x, y, z in zip(direct, mixed, mp, strict=True))

    lr = _remove(right.double, left.single, xp)
    rl = _remove(left.double, right.single, xp)
    ia = ov(left, right, lr, rl, ss)
    ai = ov(right, left, rl, lr, tuple((o.T, v.T) for o, v in ss))

    def matrix(p):
        o, v = ia[p].shape
        dm = xp.empty((o+v, o+v), dtype=xp.result_type(ia[p], ai[p]))
        dm[:o, o:], dm[o:, :o] = ia[p], ai[p].T
        for k, sl in enumerate((slice(0, o), slice(o, o+v))):
            dm[sl, sl] = ss[p][k]+dd[p][k]+tr[p][k]+.5*(a[p][k]-b[p][k])
        return dm
    return matrix(0), matrix(1)


def _lift(d):
    """From spatial doubles to fully antisymmetric spin blocks."""
    same = d-d.swapaxes(2, 3)
    return same, d, same


def _unpack(column, shapes, restricted, xp):
    """Decode the physical PySCF singlet metric or packed UADC determinant order."""
    if restricted:
        o, v = shapes[0]
        u = column[:o*v].reshape(o, v)/np.sqrt(2.)
        d = column[o*v:].reshape(o, o, v, v)/np.sqrt(2.)
        return (u, u), _lift(d)
    (o, v), (q, w) = shapes
    cursor = 0

    def take(shape):
        nonlocal cursor
        size = int(np.prod(shape))
        block = column[cursor:cursor+size].reshape(shape)
        cursor += size
        return block

    def same(n, m):
        i, j = np.tril_indices(n, -1)
        a, b = np.tril_indices(m, -1)
        d = xp.zeros((n, n, m, m))
        values = take((len(i), len(a)))
        d[i[:, None], j[:, None], a, b] = values
        d[i[:, None], j[:, None], b, a] = -values
        d[j[:, None], i[:, None], a, b] = -values
        d[j[:, None], i[:, None], b, a] = values
        return d

    u = take((o, v)), take((q, w))
    d = same(o, v), take((o, q, v, w)), same(q, w)
    if cursor != len(column):
        raise ValueError('invalid unrestricted EE vector layout')
    return u, d


def _reference(es, xp, restricted, vectors):
    """Check the common metric and return spin orbitals and MP amplitudes."""
    if getattr(es, 'f_ov', None) is not None:
        raise NotImplementedError('use a canonical RHF or UHF reference for EE transitions')
    if restricted:
        o, v = es._nocc, es._nvir
        d = vectors[:, o*v:].reshape(len(vectors), o, o, v, v)
        if not np.allclose(d, d.transpose(0, 2, 1, 4, 3), rtol=0., atol=1.e-7):
            raise ValueError('restricted EE doubles violate pair symmetry')
        gram = vectors @ vectors.T - .5*np.einsum('kijab,lijba->kl', d, d)
        if not np.allclose(gram, np.eye(len(gram)), rtol=0., atol=1.e-6):
            raise ValueError('expected orthogonal restricted roots in the EE metric')
        c = (xp.asarray(es.mo_coeff),)*2
        s = (xp.asarray(es.t1[0]),)*2
        t = _lift(xp.asarray(es.t2[0]))
    else:
        c = tuple(map(xp.asarray, es.mo_coeff))
        s = tuple(map(xp.asarray, es.t1[0]))
        t = tuple(map(xp.asarray, es.t2[0]))
    if any(x.dtype.kind != 'f' or not bool(xp.isfinite(x).all()) for x in (*s, *t)):
        raise ValueError('expected finite real ADC ground amplitudes')
    return c, s, t


def densities(es, xp, restricted, vectors, pairs, *, spin=False):
    """AO densities (p,q) ordered by the pair indices local to vectors."""
    c, s, t = _reference(es, xp, restricted, vectors)
    shapes = tuple(x.shape for x in s)
    metric = _doubles(t, t)

    def root(i):
        u, d = _unpack(xp.asarray(vectors[i]), shapes, restricted, xp)
        return _root(u, d, t, metric, xp)

    # Keep only two expanded roots and reuse the initial state. Avoid a
    # leading number-of-pairs axis on doubles-sized temporaries.
    rows = (len(pairs), es.mol.nao, es.mol.nao)
    out = xp.empty((2,)+rows if spin else rows)
    counts = xp.empty((2, len(pairs)))
    previous = None
    for k, (i, j) in sorted(enumerate(pairs), key=lambda item: item[1]):
        if previous != i:
            left = root(i)
            previous = i
        dm = _pair(left, root(j), t, s, xp)
        for p, x in enumerate(dm):
            counts[p, k] = xp.trace(x)
            y = c[p] @ x @ c[p].T
            if spin:
                out[p, k] = y
            elif p == 0:
                out[k] = y
            else:
                out[k] += y
    if not bool(xp.allclose(counts, 0., atol=1.e-8)) or not bool(xp.isfinite(out).all()):
        raise RuntimeError('invalid excited-state transition density or electron count')
    return out
