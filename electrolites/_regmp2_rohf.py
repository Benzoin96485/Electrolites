"""Semicanonical ROHF singles and the common-orbital MP2 Lagrangian."""

from ._regmp2_response import _norm


def add_singles(mp, r, density):
    """The ROHF Brillouin term is unscaled and undamped in all variants."""
    nf, xp = mp.frozen, mp.xp
    singles = []
    for n, e, f, p in zip(mp.nocc, r['e'], r['fock'], r['p']):
        gap = e[None, n:] - e[nf:n, None]
        if gap.size and not bool((xp.isfinite(gap) & (gap > 1.e-8)).all()):
            raise ValueError('ROHF singles require positive semicanonical gaps')
        v = f[nf:n, n:]
        t = -v/gap
        singles.append(float(xp.vdot(v, t)) if v.size else 0.)
        if density:
            p[nf:n, nf:n] -= t @ t.T
            p[n:, n:] += t.T @ t
            p[nf:n, n:] = t
            p[n:, nf:n] = t.T
    r['e_singles'] = tuple(singles)
    r['e_tot'] += sum(singles)


def _spatial(mp, f):
    na, nd = mp.nocc
    return f[na:, :nd], f[na:, nd:na], f[nd:na, :nd]


def _back(r, matrices):
    return sum(u @ f @ u.T for u, f in zip(r['u'], matrices))


def reference_residual(mp, r):
    """The ROHF condition is on the common rotations of both spins."""
    blocks = []
    for f, n in zip(r['fock'], mp.nocc):
        z = mp.xp.zeros_like(f)
        z[n:, :n] = f[n:, :n]
        blocks.append(z-z.T)
    return _norm(_back(r, blocks))


def relax(mp, r, *, tol=1.e-11, max_cycle=90):
    """Solve frozen spin constraints, then vd, vs and sd simultaneously.

    The commutator of F and the Z density contributes even in the
    occupied and virtual blocks of each spin. Projecting each spin
    Hessian separately onto just its VO block drops the vs-sd coupling.
    """
    from ._nuclear_response import _normalized_solve

    xp, nf, ns = mp.xp, mp.frozen, mp.nocc
    na, nd = ns
    cs, us, fs = r['c'], r['u'], r['fock']
    err = reference_residual(mp, r)
    if not 0. <= err <= 1.e-6:
        raise ValueError('tighten ROHF convergence before requesting MP2 properties')
    zero = [xp.zeros_like(f) for f in fs]

    def increment(zs):
        gv = mp._g([c @ z for c, z in zip(cs, zs)], cs)
        out = []
        for n, c, v, f, z in zip(ns, cs, gv, fs, zs):
            dy = 2*f @ z
            dy[:, :n] += 2*(c.T @ (v @ c[:, :n]))
            out.append(dy)
        return out

    core = []
    for n, g, e in zip(ns, r['grad'], r['e']):
        dc = e[nf:n, None] - e[None, :nf]
        dv = e[n:, None] - e[None, :n]
        if dc.size and float(dc.min()) <= 1.e-8:
            raise ValueError('frozen and active ROHF levels must be separated')
        if dv.size and float(dv.min()) <= 1.e-8:
            raise ValueError('positive semicanonical gap required for ROHF response')
        z = xp.zeros_like(g)
        z[nf:n, :nf] = -.5*g[nf:n, :nf]/dc
        z[:nf, nf:n] = z[nf:n, :nf].T
        core.append(z)
    yc = increment(core) if nf else zero

    def pack(a):
        return xp.concatenate([x.ravel() for x in _spatial(mp, a)])

    def skew(ys):
        return _back(r, [y-y.T for y in ys])

    def embed(x):
        k = xp.zeros_like(fs[0])
        offset = 0
        for m in _spatial(mp, k):
            m[:] = x[offset:offset+m.size].reshape(m.shape)
            offset += m.size
        zs = []
        for n, u in zip(ns, us):
            z = xp.zeros_like(k)
            z[n:, :n] = k[n:, :n]
            zs.append(u.T @ (z+z.T) @ u)
        return zs

    # Remove just the numerical SCF residual in the RHS. In ROHF the
    # separate spin VO blocks can be large even at exact stationarity.
    corr = []
    for n, f, y, a in zip(ns, fs, r['y'], yc):
        d = y+a
        d[:, :n] -= 2*f[:, :n]
        corr.append(d)
    b = -.5*pack(skew(corr))
    fa, fb = (xp.diag(u @ f @ u.T) for u, f in zip(us, fs))
    vd = (fa+fb)[na:, None] - (fa+fb)[None, :nd]
    vs = fa[na:, None] - fa[None, nd:na]
    sd = fb[nd:na, None] - fb[None, :nd]
    pre = xp.maximum(.01, xp.concatenate([x.ravel() for x in (vd, vs, sd)]))

    def aop(x):
        ax = .5*pack(skew(increment(embed(x[0]))))
        return (ax/pre)[None, :] - x

    x = xp.zeros_like(b)
    has_source = _norm(b) > tol
    if has_source:
        x = _normalized_solve(aop, b/pre, xp, tol/max(1., _norm(pre)), max_cycle)
    zr = embed(x)
    yr = increment(zr) if has_source else zero
    residual = _norm(.5*pack(skew(yr))-b)
    if not 0. <= residual <= max(1.e-9, 10*tol):
        raise RuntimeError(f'ROHF MP2 orbital response residual {residual:.3g}')
    for s in (0, 1):
        r['p'][s] += core[s]+zr[s]
        y = r['y'][s]
        y += yc[s]+yr[s]
        r['grad'][s] = y-y.T
    stationarity = _norm(skew(r['y']))
    if not 0. <= stationarity <= 1.e-8 + 10*err:
        raise RuntimeError(f'nonstationary common ROHF Lagrangian ({stationarity:.3g})')
    return dict(reference_residual=err, residual=residual, stationarity=stationarity,
                max_core=max(map(_norm, core)), max_vo=_norm(x))
