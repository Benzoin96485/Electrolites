"""Response of the virtual Fock matrix in a fixed canonical frame.

The pair and triples equations are covariant under rotations of the virtual
orbitals. The response of the eigenvectors of the Fock matrix is therefore not
needed. It divides by orbital energy gaps and is undefined at degeneracy.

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
    return x[..., None]*xp.eye(x.shape[-1], dtype=x.dtype)


def _diagonal(f, xp):
    return xp.diagonal(ad.primal(f), axis1=-2, axis2=-1)


def frame(f):
    """Fock matrix in its eigenbasis, and the constant eigenvectors."""
    xp = ad._xp([f])
    w, u = xp.linalg.eigh(ad.primal(f))

    def reverse(bar):
        return (u @ ((bar+_t(bar))*.5) @ _t(u),)

    return ad.operation(_embed(w, xp), [f], reverse), u


def natural_spectrum(density, linalg=None):
    """Primal occupations and vectors, sorted before the cut is known.

    The reference code passes its own linalg for ordinary and tangent
    evaluation. In the adjoint defer the entire eigenvector derivative
    until the cut is known, including for batches of equal-size densities.
    """
    xp = ad._xp([density])
    w, u = xp.linalg.eigh(ad.primal(density))
    return w[..., ::-1], u[..., ::-1]


def _space_response(w, u, n, full=False):
    """Pullback for rotations across a single selected-space boundary."""
    xp = ad._xp([u])
    kept, dropped = u[..., :n], u[..., n:]
    if not n or n >= w.shape[-1]:
        # Checkpoint replay still needs the input density to reproduce the
        # primal vectors and selection, even when their derivative is zero.
        shape, dtype = u.shape, u.dtype
        return lambda _: (xp.zeros(shape, dtype=dtype),)
    gap = w[..., None, :n]-w[..., n:, None]
    # The same scale-aware boundary test as reverse.eigh, independently
    # for each pair/triplet. Never divide by a gap internal to either set.
    tol = 32*w.shape[-1]*np.finfo(w.dtype).eps*xp.max(abs(w), axis=-1)
    if bool(xp.any(xp.min(abs(gap), axis=(-2, -1)) <= tol)):
        raise ValueError('PNO/TNO selection splits a degenerate eigenvalue block')

    def reverse(bar):
        mix = _t(dropped) @ bar[..., :n]
        if full:
            # A prefix energy can use the discarded columns as well.
            mix -= _t(bar[..., n:]) @ kept
        z = dropped @ (mix/gap) @ _t(kept)
        return ((z+_t(z))*.5,)

    return reverse


def retained_space(density, occupations, vectors, n):
    """Keep a PNO/TNO space with no rotations within the retained block.

    Columns of vectors and their occupations are sorted together. Only
    rotations across the cut enter the derivative of the selected space.
    The Fock matrix within that space is handled separately by frame().
    """
    w, u = ad.primal(occupations), ad.primal(vectors)
    return ad.operation(u[..., :n], [density], _space_response(w, u, n))


def prefix_space(density, occupations, vectors):
    """Bind one PNO cut after the energy prefixes have determined the rank.

    The spin-orbital correction uses those same prefixes. Both paths
    through the eigenvectors must use the same cross-space rotation.
    Each pair has its own decision, made once before the reverse sweep.
    """
    w, u = ad.primal(occupations), ad.primal(vectors)
    response = None

    def reverse(bar):
        if response is None:
            raise RuntimeError('missing cut for PNO energy prefix')
        return response(bar)

    full = ad.operation(u, [density], reverse)

    def select(n):
        nonlocal response
        if response is not None:
            raise RuntimeError('a PNO energy prefix must use a single cut')
        response = _space_response(w, u, n, full=True)
        return full[:, :n]

    return full, select


def tied_triplets(parent, current, energies):
    """True only when a tied (T0) boundary exchanged strong and weak labels."""
    if parent is None or np.array_equal(parent, current):
        return False
    if not np.array_equal(np.sort(parent), np.sort(current)):
        return False
    e = ad.primal(energies)[parent != current]
    return bool(e.max()-e.min() <= 1e-8*abs(e).max())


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
    s = xp.asarray(ad.primal(shift))[..., None, None, None]
    gap = s-e[..., :, None, None]-e[..., None, :, None]-e[..., None, None, :]
    t = ad.primal(w)/gap

    def reverse(bar):
        z = bar/gap
        return z, -(z*t).sum(axis=(-3, -2, -1)), triples_bar(z, t)

    return ad.operation(t, [w, shift, f], reverse)


def off_diagonal(bar):
    """Remove the part that the orbital energies already carry."""
    n = bar.shape[-1]
    bar[..., range(n), range(n)] = 0.
    return bar


def _packed(layout, seed, vector, targets, limit=128 << 20):
    """Contract each rank in batches without storing dense pair indices.

    Packed singles and diagonal doubles can contribute to the same Fock
    block. Only the *amplitudes* of a diagonal pair are mirrored. Its
    residual was sampled on one triangle, so its cotangent is zero elsewhere.
    Mix host Krylov and device arrays one bounded batch at a time.
    """
    xp = ad._xp([seed, vector])
    groups, offset = {}, 0
    for key, n, kind in layout:
        size = n*(n+1)//2 if kind == 'lower' else n**kind
        groups.setdefault((n, kind, size, targets[key]), []).append((key, offset))
        offset += size
    if seed.size != offset or vector.size != offset:
        raise ValueError('packed DLPNO amplitude and residual layouts disagree')

    bars = {}
    for (n, kind, size, target), group in groups.items():
        if not n:
            for key, _ in group:
                bars[key] = target.empty((0, 0))
            continue
        step = max(1, limit//(8*10*max(size, n*n)))
        if kind == 'lower':
            a, b = xp.tril_indices(n)
        for start in range(0, len(group), step):
            chunk = group[start:start+step]
            keys, starts = zip(*chunk)
            shape = (len(keys), n, n)

            def gather(x):
                src = ad._xp([x])
                index = src.asarray(starts)[:, None]+src.arange(size)
                return xp.asarray(x[index])

            z, t = gather(seed), gather(vector)
            if kind == 1:
                values = z[..., :, None]*t[..., None, :]
            elif kind == 3:
                values = triples_bar(z.reshape(*shape, n), t.reshape(*shape, n))
            else:
                if kind == 'lower':
                    zl, tl = z, t
                    z, t = xp.zeros(shape), xp.empty(shape)
                    z[:, a, b] = zl
                    t[:, a, b] = tl
                    t[:, b, a] = tl
                else:
                    z, t = z.reshape(shape), t.reshape(shape)
                values = z @ _t(t) + _t(z) @ t
            off_diagonal(values)
            if target is np and xp is not np:
                values = values.get()
            for key, value in zip(keys, values):
                bars[key] = bars[key]+value if key in bars else value
    return bars


def root_response(variables, vector):
    """Fock matrices entering an amplitude equation, and their pullback.

    The residual itself holds the orbital energies only. The input vector
    contains the solution. The pullback takes the packed residual multipliers.
    """
    state = variables.state
    if variables.triples:
        keys, focks = range(len(state.T3)), list(state.f_tno)
        layout = [(k, len(t), 3) for k, t in enumerate(state.T3)]
    else:
        # Snapshot only block sizes. Later PNO truncation changes the state.
        layout = [(state.pl.ij[i, i], t.size, 1)
                  for i, t in enumerate(state.T1)] if variables.cc else []
        keys = list(variables.pairs)
        layout.extend((p, len(state.T[p]), 'lower' if p in variables.diag else 2) for p in keys)
        focks = [state.f_pno[p] for p in keys]
    targets = {k: ad._xp([f]) for k, f in zip(keys, focks)}

    def reverse(seed):
        bars = _packed(layout, seed, vector, targets)
        return tuple(targets[k].asarray(bars[k]) for k in keys)

    return focks, reverse
