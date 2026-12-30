"""Analytic central (T) shares for canonical CIM and UCIM.

A slab keeps all i,j at one k so that *both* occupied slots contracted
against the projected i slot can contribute a full off-diagonal Fock bar.
The factors of 2 and 3 below only use j/k and a/b/c permutation symmetry.
The projection on i need not commute with the occupied Fock matrix.
"""
import numpy as np

from ._ucim_cc import _expand
from .cc_triples import _ein, _need
from .dlpno import reverse as ad


def _terms(k, t, d, ooov, oovv, ovvv):
    """Three occupied cycles of each of the three numerator contractions."""
    connected = (
        (1, 'jae,iecb', d[:, k], ovvv),
        (1, 'iae,jecb', d[k], ovvv),
        (1, 'ijae,ecb', d, ovvv[k]),
        (-1, 'imbc,jma', d, ooov[:, k]),
        (-1, 'jmbc,ima', d, ooov[k]),
        (-1, 'mbc,ijma', d[k], ooov))
    singles = (
        (1, 'ia,jbc', t, oovv[:, k]),
        (1, 'ja,ibc', t, oovv[k]),
        (1, 'a,ijbc', t[k], oovv))
    return connected, singles


def _cycles(x):
    return x+x.transpose(0, 1, 3, 4, 2)+x.transpose(0, 1, 4, 2, 3)


def _sum(parts):
    """Discard individual products immediately, retaining just their sum."""
    z = None
    for sign, spec, a, b in parts:
        term = _ein(spec+'->ijabc', a.v, b.v)
        if z is None:
            z = term
        elif sign > 0:
            z += term
        else:
            z -= term
    return _cycles(z)


def _backward(parts, seed, args):
    """Transpose the cyclic sum and its binary contractions, then the slices."""
    seed = _cycles(seed)
    xs, bars = [], []
    for sign, spec, a, b in parts:
        i, j = spec.split(',')
        xs.extend((a, b))
        bars.extend((sign*_ein('ijabc,'+j+'->'+i, seed, b.v),
                     sign*_ein('ijabc,'+i+'->'+j, seed, a.v)))
    return ad.Linearization(xs, args)(bars, release_graph=True)


def _pairing(x, y, axis):
    n = x.shape[axis]
    return x.swapaxes(0, axis).reshape(n, -1) @ y.swapaxes(0, axis).reshape(n, -1).T


def _slab(k, p, inverse, args, bars, do, dv):
    """D A = W, E = <A, P Z>/36 where Z=W+V.

    bar(Z)=P A/36, Lambda=D^-1 P Z/36, bar(W)=Lambda+bar(Z).
    The contribution from D is -<Lambda,dD A>.
    """
    w, v = _terms(k, *args)
    a = _sum(w)
    z = _sum(v)
    z += a
    a *= inverse
    dz = (p @ a.reshape(len(p), -1)).reshape(a.shape)
    dz /= 36.
    energy = (dz*z).sum()
    lam = (p @ z.reshape(len(p), -1)).reshape(z.shape)
    del z
    lam *= inverse
    lam /= 36.
    do -= _pairing(lam, a, 0)+2*_pairing(lam, a, 1)
    dv += 3*_pairing(lam, a, 2)
    del a
    lam += dz
    for terms, seed in ((w, lam), (v, dz)):
        for bar, value in zip(bars, _backward(terms, seed, args), strict=True):
            bar += value
    return energy


def triples(xp, job, b, fo, fv, rotations, singles, doubles):
    """One scalar on the CC tape, with amplitude, integral and Fock sources."""
    copies = 2 if len(b) == 1 else 1
    no, nv = ([len(x) for x in half]*copies for half in (fo, fv))
    o, v = sum(no), sum(nv)
    if sum(map(min, no, nv)) < 3:
        return 0.
    # All tensors are real. Include spin expansion, the three integral
    # sectors, reverse scatter, temporary transposes and one (i,j,a,b,c) slab.
    size = (10*(o*o+o*v+v*v)*b[0].shape[-1]+14*(o*v)**2
            + 12*(o**3*v+o*v**3)+12*o**2*v**3)
    _need(xp, job.max_memory, 8*size, 'CIM central (T) response')
    mid = no[0]
    occ = slice(0, mid), slice(mid, o)
    vir = slice(0, nv[0]), slice(nv[0], v)
    p = xp.zeros((o, o))
    selected = np.tile(job.central, copies)
    for ix, u in zip(occ, rotations, strict=True):
        central = u[xp.asarray(selected[ix])]
        p[ix, ix] = central.T @ central

    args = _expand(ad.Numpy(xp), b*copies, no, nv, singles, doubles)
    bars = [xp.zeros_like(x.v) for x in args]
    do, dv = xp.zeros((o, o)), xp.zeros((v, v))
    eo, ev = (xp.concatenate([xp.diag(f.v) for f in block]*copies) for block in (fo, fv))
    so = (xp.arange(o) >= mid).astype(xp.int8)
    sv = (xp.arange(v) >= nv[0]).astype(xp.int8)
    beta = so[:, None]+so
    count = sv[:, None, None]+sv[:, None]+sv
    eij = eo[:, None]+eo
    eabc = ev[:, None, None]+ev[:, None]+ev
    energy = 0.
    for k in range(o):
        # Only conserving sectors have a well-defined, strictly negative
        # denominator. Projecting i can populate repeated occupied indices
        # in Lambda, so do not remove those entries before differentiation.
        allowed = (beta+int(k >= mid))[:, :, None, None, None] == count
        gap = (eij+eo[k])[:, :, None, None, None]-eabc
        inverse = xp.where(allowed, 1./xp.where(allowed, gap, 1.), 0.)
        del gap, allowed
        energy += _slab(k, p, inverse, args, bars, do, dv)
        del inverse
    inputs = list(args)+fo+fv
    for mat, indices in ((do, occ), (dv, vir)):
        pair = [.5*(mat[ix, ix]+mat[ix, ix].T) for ix in indices]
        bars.extend([sum(pair)] if copies == 2 else pair)
    return ad.operation(energy, inputs, lambda seed: tuple(seed*y for y in bars))
