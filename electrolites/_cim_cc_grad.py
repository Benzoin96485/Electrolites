"""Weighted canonical CIM-CCSD Lagrangian in a fixed orbital frame.

Each cluster has its own primal and transpose solve. The CCSD residual is
independent of which centers and environmental pairs are requested. The
transpose source is the derivative of those shares, not a rescaled Lambda
of the full cluster. See docs/M5_CIM_CC_GRAD.md.
"""
import numpy as np

from . import cc_family as cf
from . import pccsd
from ._cim_pairs import Interactions, _product, _product_bars, _project
from ._population import host
from .cc_triples import Factors, _need
from .dlpno import reverse as ad

_LADDER_BYTES = 64 << 20


def _ladder(xp, t, a, b):
    """Contract T_ij^ef (ae|bf), with two different T1-dressed factors.

    Cache one small ladder, or tile over a and recompute each slab on
    demand. The iterative transpose needs all three input derivatives:
    even the two factors depend on the singles.
    """
    if not t.size:
        return t
    ni, nj, na, nb = t.shape
    step = max(1, _LADDER_BYTES//(8*na*nb*nb))
    rank = a.shape[2]
    tf = t.v.reshape(ni*nj, na*nb)
    af = a.v.reshape(na*na, rank)
    bf = b.v.reshape(nb*nb, rank)

    def layout(x, ne, nf):
        return x.reshape(-1, ne, nf, nb).transpose(0, 2, 1, 3).reshape(-1, ne*nb)

    def slab(lo, hi):
        return layout(af[lo*na:hi*na] @ bf.T, na, nb)

    cache = slab(0, na) if step >= na else None
    out = xp.empty((ni*nj, na, nb))
    for lo in range(0, na, step):
        hi = min(lo+step, na)
        v = cache if cache is not None else slab(lo, hi)
        out[:, lo:hi] = (tf @ v.T).reshape(ni*nj, hi-lo, nb)

    def reverse(g):
        gt, ga, gb = xp.zeros_like(tf), xp.empty_like(af), xp.zeros_like(bf)
        for lo in range(0, na, step):
            hi = min(lo+step, na)
            y = g[:, :, lo:hi].reshape(ni*nj, -1)
            gt += y @ (cache if cache is not None else slab(lo, hi))
            gv = layout(y.T @ tf, nb, na)
            ga[lo*na:hi*na] = gv @ bf
            gb += gv.T @ af[lo*na:hi*na]
        return gt.reshape(t.shape), ga.reshape(a.shape), gb.reshape(b.shape)

    return ad.operation(out.reshape(t.shape), [t, a, b], reverse)


class _Integrals(cf._Factored):
    """MO integral blocks for the ordinary spin-blocked CC equations."""

    def ladder(self, t, s, u):
        a = self.b[s][self.nocc[s]:, self.nocc[s]:]
        b = self.b[u][self.nocc[u]:, self.nocc[u]:]
        return _ladder(self.xp, t, a, b)


def _dress(xp, no, b, fo, fv, singles):
    """T1 similarity transform of cc_triples._dress with general Foo, Fvv."""
    ein = ad.einsum
    z = sum(ein('iaP,ia->P', x[:n, n:], t) for x, n, t in zip(b, no, singles))
    if len(b) == 1:
        z = 2*z
    fock, fac = [], []
    for s, n in enumerate(no):
        x, t = b[s], singles[s]
        h = ad.Numpy(xp).zeros(x.shape[:2])
        h[:n, :n], h[n:, n:] = fo[s], fv[s]
        h += ein('pqP,P->pq', x, z)-ein('piP,iqP->pq', ein('paP,ia->piP', x[:, n:], t), x[:n])
        h[n:] -= t.T @ h[:n]
        h[:, :n] += h[:, n:] @ t.T
        d = x.copy()
        d[n:] -= ein('ka,kqP->aqP', t, x[:n])
        d[:, :n] += ein('pdP,id->piP', d[:, n:], t)
        fock.append(h)
        fac.append(d)
    return fock, fac


def _residual(eng, t2):
    """CCSD after dressing. Include -D*T in both equations via the Fock blocks.

    The doubles part reuses the CCD contractions of the energy solver.
    In the singles part factor the three-virtual and three-occupied terms
    through Y_iaP = sum_me T_im^ae B_meP, including the partner spin.
    """
    no, f, b, ein = eng.nocc, eng.fock, eng.ints.b, ad.einsum
    _, r2 = eng.residual(None, t2, (None, t2))
    r1 = []
    for s in eng.spins():
        n = no[s]
        y, x = 0., f[s][n:, :n].T
        for w, m in enumerate(no):
            t = cf._order(t2, s, w)
            y += ein('imae,meP->iaP', t, b[w][:m, m:])
            x += ein('imae,me->ia', t, f[w][:m, m:])
        x += ein('ifP,afP->ia', y, b[s][n:, n:])-ein('maP,miP->ia', y, b[s][:n, :n])
        r1.append(x)
    for s, u in eng.pairs():
        v = eng.get(s, 'vo', u, 'vo')
        r2[s, u] += v.transpose(1, 3, 0, 2)
        if s == u:
            r2[s, u] -= v.transpose(3, 1, 0, 2)
    return ad.concatenate([a.ravel() for a in (*r1, *r2.values())])


def _physical(eng, x, t1, t2):
    """Keep the transpose source and Krylov vectors on the physical manifold."""
    a, d = eng.unpack(x, t1, t2)
    if eng.restricted:
        t = d[0, 1]
        return a, eng.pack2({(0, 1): .5*(t+t.transpose(1, 0, 3, 2))})
    for s in eng.spins():
        t = d[s, s]
        t = t-t.transpose(1, 0, 2, 3)
        d[s, s] = .25*(t-t.transpose(0, 1, 3, 2))
    return a, d


def _pairs(eng, rotations, weight, singles, doubles):
    """Ordered LMO shares of the CC energy. Symmetric mask for unlike spins."""
    xp, energy = eng.xp, 0.
    n = eng.nocc[0]
    for s, u in eng.pairs():
        t = doubles[s, u]
        if not t.size or (s == u and min(t.shape) < 2):
            continue
        g = eng.v2[s, u]
        product = ad.einsum('ia,jb->ijab', singles[s], singles[u])
        t += product
        if eng.restricted:
            g = 2*g-g.transpose(1, 0, 2, 3)
            w = weight
        elif s == u:
            t -= product.transpose(1, 0, 2, 3)
            w = .25*(weight[n:, n:] if s else weight[:n, :n])
        else:
            w = .5*(weight[:n, n:]+weight[n:, :n].T)
        rotations_s, rotations_u = rotations[s], rotations[u]
        a = _project(g, rotations_s, rotations_u, xp.asarray(w))
        energy += (t*a).sum()
    return energy


def _adjoint(xp, x, residual, diagonal, energy, info):
    """One weighted CC transpose solve, checking both original residuals."""
    primal = float(abs(residual.v).max())
    if not np.isfinite(primal) or primal > 1e-8:
        raise RuntimeError(f'CIM CCSD response residual {primal:.2e} exceeds 1e-8')
    if not bool(xp.all(diagonal > 0.)):
        raise ValueError('CIM CCSD response needs positive excitation gaps')
    transpose = ad.Linearization([residual], [x])
    rhs = -ad.gradients(energy, [x])[0]

    def matvec(y):
        return transpose([y])[0]

    opt = dict(restart=32, maxiter=20, atol=1e-12, rtol=1e-10)
    if xp is np:
        from scipy.sparse.linalg import LinearOperator, gmres
        op = LinearOperator((x.size, x.size), matvec=matvec, dtype=float)
        pre = LinearOperator(op.shape, matvec=lambda v: v/diagonal, dtype=float)
        history = []
        lam, status = gmres(op, rhs, M=pre, callback=history.append, callback_type='pr_norm', **opt)
        iterations = len(history)
    else:
        from .dlpno.krylov_gpu import gmres
        lam, stats = gmres(matvec, rhs, diagonal, **opt)
        status, iterations = stats['status'], stats['iterations']
    err = float(abs(matvec(lam)-rhs).max())
    if status or not np.isfinite(err) or err > 1e-9:
        raise RuntimeError(f'CIM CCSD adjoint failed (status {status}, error {err:.2e})')
    info.update(variables=x.size, primal_residual=primal, adjoint_residual=err,
                iterations=iterations, backend=xp.__name__)
    return lam


def _solve(job, xp, factors, frames, weight, info):
    """Return the energy plus factor and Fock bars for one fixed domain."""
    restricted = len(frames) == 1
    no = [a.occ.shape[1] for a in frames]
    if restricted:
        from .cim import _ccsd
        eps = [xp.asarray(job.eps)]
        t, d = _ccsd(job, Factors(eps, factors, no))
        t1, t2 = [t], {(0, 1): d}
    else:
        from ._ucim_cc import amplitudes
        eps = [xp.asarray(e) for e in job.eps]
        _, t1, t2 = amplitudes(job, xp, factors)
    b = [ad.Variable(y) for y in factors]
    fo, fv = ([ad.Variable(xp.asarray(getattr(a, field).v)) for a in frames]
              for field in ('fo', 'fv'))
    copies = 2 if restricted else 1
    # Feed zero diagonal shifts so the entire Fock matrix enters R.
    energies = [xp.zeros_like(e) for e in eps]
    eng = pccsd._Engine(_Integrals(xp, b*copies, no*copies), energies*copies, restricted, xp)
    eng.ein = ad.einsum
    x = ad.Variable(eng.pack(t1, t2))
    singles, doubles = _physical(eng, x, t1, t2)
    # The ov factors are unchanged by dressing. Use the original factors
    # in the energy to avoid unnecessary T1 paths in the transpose source.
    rotations = [xp.asarray(a.rotation) for a in frames]*copies
    energy = _pairs(eng, rotations, weight, singles, doubles)
    if job.method.endswith('(t)'):
        from ._cim_cc_triples import triples
        e = triples(xp, job, b, fo, fv, rotations, singles, doubles)
        info['triples'] = float(ad.primal(e))
        energy += e
    eng.load(*_dress(xp, no, b, fo, fv, singles))
    residual = _residual(eng, doubles)
    gaps = [e[n:]-e[:n, None] for n, e in zip(no, eps)]*copies
    diagonal = eng.pack(gaps, {(s, u): gaps[s][:, None, :, None]+gaps[u][None, :, None, :]
                               for s, u in eng.pairs()})
    lam = _adjoint(xp, x, residual, diagonal, energy, info)
    value = float(energy.v)
    bars = ad.Linearization([energy, residual], b+fo+fv)([xp.asarray(1.), lam], release_graph=True)
    return value, bars


class CoupledCluster(Interactions):
    """One AO integral accumulator shared by all CC domains."""

    def __init__(self, base, xp, diagnostics):
        super().__init__(base, xp, diagnostics)
        self.stats = diagnostics['cc_clusters'] = []

    def _metric(self, job):
        """Auxiliary metric, or RI on the selected exact AO pair pivots."""
        xp = self.xp
        if self.exact:
            columns = self.piv[:self.b.shape[1]]
            return columns, self.b[columns], self.b
        columns = xp.asarray(np.flatnonzero(np.isin(self.aux_atom, job.aux_atoms)))
        metric = self.m[xp.ix_(columns, columns)]
        if xp is np:
            root = np.linalg.cholesky(metric)
        else:
            import cupyx
            with cupyx.errstate(linalg='raise'):
                root = xp.linalg.cholesky(metric)
        return columns, root, self.b[:, columns]

    def cluster(self, job, frames, weight):
        """Retain only orbital and integral bars after a cluster solve.

        B = X L^-T, M = L L^T. The energy and residuals only see B B^T.
        Thus Xbar = Bbar L^-1 and the symmetric part of Mbar is the
        symmetric part of -1/2 (B L^-1)^T Xbar, summed over spins.
        In the pivoted exact model X uses A[:,P] and M = A[P,P].
        """
        xp = self.xp
        if len(frames) == 2:
            from .ucim import _has_doubles
            if not _has_doubles(job):
                self.stats.append(dict(variables=0, primal_residual=0., adjoint_residual=0.,
                                       iterations=0, backend=xp.__name__))
                if job.method.endswith('(t)'):
                    self.stats[-1]['triples'] = 0.
                return 0.
        if xp is np:
            from scipy.linalg import solve_triangular
        else:
            from cupyx.scipy.linalg import solve_triangular
        self.has_blocks = True
        no, nv = (max(getattr(y, k).shape[1] for y in frames) for k in ('occ', 'vir'))
        n = sum((y.occ.shape[1]+y.vir.shape[1])**2 for y in frames)
        ladder = min(8*nv**4, max(_LADDER_BYTES, 8*nv**3))
        size = 8*(12*n*max(self.b.shape)+len(frames)*(300*(no*nv)**2+10*no**4))
        _need(xp, self.max_memory, size+(6+2*len(frames))*ladder, 'CIM CCSD adjoint')
        columns, root, raw = self._metric(job)
        keep = xp.asarray(np.isin(self.ao_atom, job.ao_atoms))[:, None]
        products, factors = [], []
        for a in frames:
            c = xp.hstack((xp.asarray(a.occ.v), xp.asarray(a.vir.v)))*keep
            q = _product(c, c, self.i, self.j)
            products.append((c, q))
            b = q @ raw
            if not self.exact:
                b = solve_triangular(root, b.T, lower=True).T
            factors.append(xp.ascontiguousarray(b.reshape(c.shape[1], c.shape[1], len(root))))
        info = {}
        energy, bars = _solve(job, xp, factors, frames, weight, info)
        self.stats.append(info)
        metric_bar = self.bar if self.exact else self.bm
        variables = [p for a in frames for p in a.variables()]
        gradients = []
        num = len(frames)
        for s, (c, q) in enumerate(products):
            if not c.size:
                gradients.extend(np.zeros(x.shape) for x in frames[s].variables())
                continue
            b = factors[s].reshape(-1, len(root))
            db = bars[s].reshape(b.shape)
            y = solve_triangular(root, b.T, lower=True, trans='T')
            dx = solve_triangular(root, db.T, lower=True, trans='T').T
            self.bar[:, columns] += q.T @ dx
            metric_bar[xp.ix_(columns, columns)] -= .5*(y @ dx)
            dq = (db if self.exact else dx) @ raw.T
            a, d = _product_bars(xp, dq, c, c, self.idx)
            dc = host((a+d)*keep)
            i = frames[s].occ.shape[1]
            gradients.extend((dc[:, :i], dc[:, i:], host(bars[num+s]), host(bars[2*num+s])))
        return ad.operation(np.asarray(energy), variables,
                            lambda seed: tuple(seed*b for b in gradients))
