"""Response of the virtual Fock matrix in a fixed canonical frame.

The pair and triples equations are covariant under rotations of the virtual
orbitals. The response of the eigenvectors of the Fock matrix is therefore not
needed. It divides by orbital energy gaps and is undefined for degenerate
orbitals, which every molecule with threefold or higher symmetry has.

The eigenvectors are constants here. The Fock matrix in their basis is
diagonal, but its off-diagonal derivatives do not vanish. Each expression with
orbital energies must return the derivative for the full matrix. Arrays can
have leading batch dimensions.
"""
import numpy as np

from . import reverse as ad


def _t(x):
    return x.swapaxes(-1, -2)


def _embed(x, xp):
    return x[..., None]*xp.eye(x.shape[-1])


def _diagonal(f, xp):
    return xp.diagonal(ad.primal(f), axis1=-2, axis2=-1)


def frame(f):
    """Fock matrix in its eigenbasis, and the constant eigenvectors."""
    xp = ad._xp([f])
    w, u = xp.linalg.eigh(ad.primal(f))

    def reverse(bar):
        return (u @ ((bar+_t(bar))*.5) @ _t(u),)

    return ad.operation(_embed(w, xp), [f], reverse), u


def quotient(k, shift, left, right):
    """k_ab/(shift - e_a - e_b), with the Fock matrices of both indices."""
    xp = ad._xp([k])
    s = xp.asarray(ad.primal(shift))[..., None, None]
    gap = s-_diagonal(left, xp)[..., :, None]-_diagonal(right, xp)[..., None, :]
    t = ad.primal(k)/gap

    def reverse(bar):
        z = bar/gap
        return z, -(z*t).sum(axis=(-2, -1)), z @ _t(t), _t(z) @ t

    return ad.operation(t, [k, shift, left, right], reverse)


def triples_bar(y, t):
    """Sum over the three virtual indices of y_a.. t_b.. (y, t are arrays)."""
    n, total = y.shape[-1], 0.
    lead = y.shape[:-3]
    for axis in (-3, -2, -1):
        rows = [ad._xp([x]).moveaxis(x, axis, -3).reshape(lead+(n, n*n)) for x in (y, t)]
        total = total+rows[0] @ _t(rows[1])
    return total


def triples_quotient(w, shift, f):
    """w_abc/(shift - e_a - e_b - e_c) with the full Fock matrix f."""
    xp = ad._xp([w])
    e = _diagonal(f, xp)
    gap = ad.primal(shift)-e[:, None, None]-e[None, :, None]-e[None, None, :]
    t = ad.primal(w)/gap

    def reverse(bar):
        z = bar/gap
        return z, -(z*t).sum(), triples_bar(z, t)

    return ad.operation(t, [w, shift, f], reverse)


def off_diagonal(bar):
    """Remove the part that the orbital energies already carry."""
    n = bar.shape[-1]
    bar[..., range(n), range(n)] = 0.
    return bar


def _pairs(layout, seed, vector):
    """Off-diagonal response of R1 = f t and R2 = f T + T f."""
    bars, offset = {}, 0
    for p, n, ix in layout:
        size = n if ix is None else len(ix[0])
        part = slice(offset, offset+size)
        if ix is None:
            bar = np.outer(seed[part], vector[part])
        else:
            z, t = np.zeros((n, n)), np.zeros((n, n))
            z[ix], t[ix] = seed[part], vector[part]
            if size < n*n:
                t = t+t.T-np.diag(np.diag(t))
            bar = z @ t.T+z.T @ t
        bars[p] = bars[p]+bar if p in bars else bar
        offset += size
    return bars


def _triples(ranks, seed, vector, limit=256 << 20):
    """Off-diagonal response of R3 = f T3 for all three indices."""
    xp = ad._xp([seed])
    offsets = np.cumsum(np.append(0, ranks**3))
    bars = [None]*len(ranks)
    for n in np.unique(ranks):
        rows = np.where(ranks == n)[0]
        step = max(1, limit//(8*8*int(n)**3))
        for start in range(0, len(rows), step):
            chunk = rows[start:start+step]
            ix = offsets[chunk][:, None]+np.arange(n**3)
            shape = (len(chunk), n, n, n)
            z, t = (xp.asarray(x[ad._xp([x]).asarray(ix)]).reshape(shape) for x in (seed, vector))
            values = triples_bar(z, t)
            values = values.get() if xp is not np else values
            for t, bar in zip(chunk, values):
                bars[t] = bar
    return bars


def root_response(variables, vector):
    """Fock matrices entering an amplitude equation, and their pullback.

    The residual itself holds the orbital energies only. ``vector`` is the
    solution and the pullback takes the multipliers of the packed residual.
    """
    state = variables.state
    if variables.triples:
        ranks = np.asarray([len(t) for t in state.T3])
        keys, focks = range(len(ranks)), list(state.f_tno)
    else:
        # Singles first. The pair list of the state can change later.
        layout = [(state.pl.ij[i, i], t.size, None)
                  for i, t in enumerate(state.T1)] if variables.cc else []
        for p in variables.pairs:
            n = len(state.T[p])
            full = np.unravel_index(np.arange(n*n), (n, n))
            layout.append((p, n, variables.diag.get(p, full)))
        keys = variables.pairs
        focks = [state.f_pno[p] for p in keys]
    backends = [ad._xp([f]) for f in focks]

    def reverse(seed):
        if variables.triples:
            bars = _triples(ranks, seed, vector)
        else:
            bars = _pairs(layout, *(x.get() if hasattr(x, 'get') else x for x in (seed, vector)))
        return tuple(xp.asarray(off_diagonal(bars[k])) for k, xp in zip(keys, backends))

    return focks, reverse
