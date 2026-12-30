"""Spin-block derivatives of the UHF ADC(2) Rayleigh quotient.

Four-index tensors use ijab spin pairs (s,t,s,t). The beta-alpha
block is a view. No padded spin-orbital ERI or doubles matrix is built.
See docs/M3_UADC_GRAD.md for the energy and the spin multiplicities.
"""
import numpy as np


_PAIRS = ((0, 0), (0, 1), (1, 1))
_ALL = (*_PAIRS, (1, 0))


def _complete(data):
    data[1, 0] = data[0, 1].transpose(1, 0, 3, 2)
    return data


def _mask(a, i, j):
    if len(i):
        a[i] = 0.
    if len(j):
        a[:, j] = 0.


def amplitudes(eris, eps, occ, excluded, xp):
    """Antisymmetric spin integrals, denominators and masked MP1 amplitudes."""
    gap = [e[:n, None]-e[None, n:] for n, e in zip(occ, eps)]
    g, den, t = {}, {}, {}
    for (s, u), name in zip(_PAIRS, ('ovvo', 'ovVO', 'OVVO')):
        a = xp.asarray(getattr(eris, name)[:]).transpose(0, 3, 1, 2)
        g[s, u] = a-a.swapaxes(2, 3) if s == u else a
        den[s, u] = gap[s][:, None, :, None]+gap[u][None, :, None, :]
        t[s, u] = g[s, u]/den[s, u]
        _mask(t[s, u], excluded[s], excluded[u])
    return _complete(t), _complete(g), den


def correlation(t, g, xp):
    return sum((.25 if s == u else 1.)*float(xp.vdot(t[s, u], g[s, u])) for s, u in _PAIRS)


def unpack(kind, vector, occ, vir, xp):
    """Unpack PySCF's physical spin sectors, including the EA mixed-pair order."""
    start = 0

    def take(*shape):
        nonlocal start
        stop = start+int(np.prod(shape))
        a = vector[start:stop].reshape(shape)
        start = stop
        return a

    d = {}
    if kind == 'ee':
        y = [take(i, a) for i, a in zip(occ, vir)]
        for s, u in _PAIRS:
            if s != u:
                d[s, u] = take(*occ, *vir)
                continue
            n, m = occ[s], vir[s]
            i, j = xp.tril_indices(n, -1)
            a, b = xp.tril_indices(m, -1)
            x = xp.zeros((n, n, m, m))
            q = take(len(i), len(a))
            i, j = i[:, None], j[:, None]
            x[i, j, a, b], x[j, i, a, b] = q, -q
            x[i, j, b, a], x[j, i, b, a] = -q, q
            d[s, u] = x
        _complete(d)
    else:
        one, two = (vir, occ) if kind == 'ip' else (occ, vir)
        y = [take(i) for i in two]
        for s, u in ((0, 0), (1, 0), (0, 1), (1, 1)):
            n, m = one[s], two[s]
            if s == u:
                i, j = xp.tril_indices(m, -1)
                x = xp.zeros((n, m, m))
                q = take(n, len(i))
                x[:, i, j], x[:, j, i] = q, -q
            elif kind == 'ip':
                x = take(n, m, two[u])
            else:
                x = take(n, two[u], m)
            d[s, u] = x if kind == 'ip' else x.swapaxes(1, 2)
    if start != len(vector):
        raise ValueError('unexpected UADC vector dimensions')
    return y, d


def _project(b, s, u):
    """Adjoint on tensors antisymmetric in holes and particles."""
    if s != u:
        return .5*(b[s, u]+b[u, s].transpose(1, 0, 3, 2))
    z = b[s, u]-b[s, u].swapaxes(0, 1)
    return .25*(z-z.swapaxes(2, 3))


def _second(b, x, hole, particle, y, ein):
    """Accumulate the second-order singles interaction bilinear form."""
    if y is not None:
        z = [sum(ein('ia,ijab->jb', y[s], x[s, u]) for s in (0, 1)) for u in (0, 1)]
    for s, u in _ALL:
        scale = .5 if s == u else 1.
        if hole is not None:
            b[s, u] -= scale*ein('ik,kjab->ijab', hole[s], x[s, u])
        if particle is not None:
            b[s, u] -= scale*ein('ac,ijcb->ijab', particle[s], x[s, u])
        if y is not None:
            b[s, u] += ein('ia,jb->ijab', y[s], z[u])


def _charged(kind, y, d, oo, vv, add, ein):
    """First-order couplings, singles and doubles Fock derivatives."""
    ip = kind == 'ip'
    sign = -1 if ip else 1
    pair, other = (oo, vv) if ip else (vv, oo)
    one = [ein('i,j->ij', v, v) for v in y]
    for s in (0, 1):
        pair[s] += sign*one[s]
    for (s, u), x in d.items():
        factor = sign*(.5 if s == u else 1.)
        pair[s] += factor*ein('ajk,alk->jl', x, x)
        pair[u] += factor*ein('ajk,ajl->kl', x, x)
        other[s] -= factor*ein('ajk,bjk->ab', x, x)
        if ip:
            add(s, 'ov', u, 'oo', -2*ein('ajk,i->jaki', x, y[u]))
        else:
            step = max(1, (16 << 20)//(len(y[s])*len(y[u])**2))
            for i in range(0, len(x), step):
                add(s, 'ov', u, 'vv', 2*ein('icb,a->icab', x[i:i+step], y[u]), i)
    return (one, None, None) if ip else (None, one, None)


def _neutral(y, d, oo, vv, add, ein):
    hole, particle = [v @ v.T for v in y], [v.T @ v for v in y]
    for s in (0, 1):
        oo[s] -= hole[s]
        vv[s] += particle[s]
        add(s, 'oo', s, 'vv', -ein('ia,jb->ijab', y[s], y[s]))
    for (s, u), x in d.items():
        factor = .5 if s == u else 1.
        oo[s] -= factor*ein('ijab,kjab->ik', x, x)
        vv[s] += factor*ein('ijab,ijcb->ac', x, x)
        add(s, 'ov', u, 'ov', ein('ia,jb->iajb', y[s], y[u]))
        add(u, 'ov', s, 'oo', -2*ein('ijab,ka->jbik', x, y[s]))
        step = max(1, (16 << 20)//(x.shape[2]**2*x.shape[3]))
        for j in range(0, x.shape[1], step):
            add(u, 'ov', s, 'vv', 2*ein('ijab,ic->jbca', x[:, j:j+step], y[s]), j)
    return hole, particle, y


def densities(t, g, den, excluded, kind, vectors, add, xp, reference_t=None):
    """Return spin Fock adjoints and emit direct chemists' ERI derivatives."""
    def ein(expr, a, b):
        return xp.einsum(expr, a, b, optimize=True)

    occ = [t[s, s].shape[0] for s in (0, 1)]
    vir = [t[s, s].shape[2] for s in (0, 1)]
    oo, vv = [[xp.zeros((n, n)) for n in dims] for dims in (occ, vir)]
    if vectors is not None:
        b, rhs = [{k: xp.zeros_like(g[k]) for k in _ALL} for _ in range(2)]
        for v in vectors.T / np.sqrt(vectors.shape[1]):
            y, d = unpack(kind, v, occ, vir, xp)
            args = (_neutral(y, d, oo, vv, add, ein) if kind == 'ee'
                    else _charged(kind, y, d, oo, vv, add, ein))
            _second(b, t, *args, ein)
            _second(rhs, g, *args, ein)
    for s, u in _PAIRS:
        a = (t if reference_t is None else reference_t)[s, u]
        ref = (.25 if s == u else .5)*a
        direct = 2*ref
        terms = [(ref, a)]
        if vectors is not None:
            lam = _project(rhs, s, u)/den[s, u]
            _mask(lam, excluded[s], excluded[u])
            direct += _project(b, s, u)+lam
            if reference_t is None:
                terms = [(ref+lam, a)]
            else:
                terms.append((lam, t[s, u]))
        # Both spin orders contribute to the mixed integral and to the
        # same-spin derivative the direct and exchange parts contribute.
        add(s, 'ov', u, 'ov', 2*direct.transpose(0, 2, 1, 3))
        for z, x in terms:
            oo[s] -= 2*ein('ijab,kjab->ik', z, x)
            vv[s] += 2*ein('ijab,ijcb->ac', z, x)
            if s != u:
                oo[u] -= 2*ein('ijab,ikab->jk', z, x)
                vv[u] += 2*ein('ijab,ijac->bc', z, x)
    return tuple([.5*(q+q.T) for q in block] for block in (oo, vv))
