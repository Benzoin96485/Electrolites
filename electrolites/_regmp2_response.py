"""SCF adjoint for fixed-orbital spin-scaled and regularized DF-MP2."""


def _norm(x):
    return float(abs(x).max()) if x.size else 0.


def relax(mp, r, *, tol=1.e-11, max_cycle=60):
    """Augment the spin densities P and orbital derivatives Y in place.

    Per spin, add Tr(Z F) with symmetric Z to the Lagrangian. Occupied
    rotations never change the SCF potential, so core-active constraints
    can be solved first. Their potential enters the coupled VO source.
    """
    from ._nuclear_response import _normalized_solve

    xp, nf, ns = mp.xp, int(mp.frozen), mp.nocc
    cs, gs, fs = r['c'], r['grad'], r['fock']
    core, gaps = [], []
    error = 0.
    for f, g, e, n in zip(fs, gs, r['e'], ns):
        if not bool(xp.isfinite(f).all()):
            raise ValueError('non-finite reference Fock matrix')
        error = max(error, _norm(f[n:, :n]), _norm(f[nf:n, :nf]))
        if error > 1.e-6:
            raise ValueError('tighten SCF convergence and use canonical frozen orbitals')
        dc, dv = e[nf:n, None]-e[None, :nf], e[n:, None]-e[None, :n]
        if dc.size and float(dc.min()) <= 1.e-8:
            raise ValueError('frozen and active occupied levels must be separated')
        if dv.size and float(dv.min()) <= 1.e-8:
            raise ValueError('positive occupied-virtual gap required for MP2 response')
        z = xp.zeros_like(f)
        z[nf:n, :nf] = -.5*g[nf:n, :nf]/dc
        z[:nf, nf:n] = z[nf:n, :nf].T
        core.append(z)
        gaps.append(dv)

    def potential(zs):
        v = mp._g([c @ z for c, z in zip(cs, zs)], cs)
        return [c.T @ a @ c for c, a in zip(cs, v)]

    def expand(x):
        zs, i = [], 0
        for f, gap, n in zip(fs, gaps, ns):
            z = xp.zeros_like(f)
            z[n:, :n] = x[i:i+gap.size].reshape(gap.shape)
            z[:n, n:] = z[n:, :n].T
            zs.append(z)
            i += gap.size
        return zs

    def pack(mats):
        return xp.concatenate([a[n:, :n].ravel() for a, n in zip(mats, ns)])

    diag = xp.concatenate([gap.ravel() for gap in gaps])
    # The HF part of Y-Y^T is zero at a stationary reference. Subtract
    # numerical SCF residuals to preserve the zero-correlation limit.
    core_field = potential(core) if nf else core
    b = pack(fs) - .5*pack(gs) - pack(core_field)

    def correction(xs):
        return (pack(potential(expand(xs[0])))/diag)[None, :]

    x = xp.zeros_like(b)
    has_source = _norm(b) > tol
    if has_source:
        x = _normalized_solve(correction, b/diag, xp, tol/max(1., _norm(diag)), max_cycle)
    vo = expand(x)
    field = potential(vo) if has_source else vo
    residual = _norm(diag*x + pack(field) - b)
    if not bool(xp.isfinite(x).all()) or not 0. <= residual <= max(1.e-9, 10*tol):
        raise RuntimeError(f'MP2 orbital response residual {residual:.3g}')

    zs = [a+u for a, u in zip(core, vo)]
    fields = [a+u for a, u in zip(core_field, field)]
    stationarity = 0.
    for s, (z, v, f, n) in enumerate(zip(zs, fields, fs, ns)):
        r['p'][s] += z
        y = r['y'][s]
        y += 2*f @ z
        y[:, :n] += 2*v[:, :n]
        r['grad'][s] = y-y.T
        if not bool(xp.isfinite(y).all()):
            raise RuntimeError('non-finite MP2 orbital derivative')
        stationarity = max(stationarity, _norm(r['grad'][s]))
    if stationarity > 1.e-8 + 10*error:
        raise RuntimeError(f'nonstationary MP2 Lagrangian ({stationarity:.3g}), tighten SCF')
    return dict(reference_residual=error, residual=residual, stationarity=stationarity,
                max_core=max(map(_norm, core)), max_vo=_norm(x))
