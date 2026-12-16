"""PNO gauge transport for numerical initial guesses, never an AD shortcut."""
import numpy as np
from .reverse import primal


def host(x):
    x = primal(x)
    return x.get() if hasattr(x, 'get') else np.asarray(x)


def rotate_pair(new, old, metric, amplitude, *, tolerance=1e-9):
    new, old, metric, amplitude = map(host, (new, old, metric, amplitude))
    if amplitude.shape != (old.shape[1],)*2 or not np.isfinite(amplitude).all():
        return None
    u = _rotation(new, old, metric, tolerance)
    if u is not None:
        return u @ amplitude @ u.T, u


def _rotation(new, old, metric, tolerance):
    if new.shape != old.shape or not all(np.isfinite(x).all() for x in (new, old, metric)):
        return None
    identity = np.eye(old.shape[1])
    u = new.T @ metric @ old
    defects = [new.T @ metric @ new-identity, old.T @ metric @ old-identity,
               u @ u.T-identity]
    if any(np.max(abs(d), initial=0.) > tolerance for d in defects):
        return None
    return u


def _dual_frame_rotation(new, old, metric, tolerance, *, refinement=False):
    """Check a change of basis in both directions before taking its polar part.

    For a numerical guess only, the two frames can share a normalization
    defect. Such a guess must not be used for direct root reuse.
    """
    if new.shape != old.shape or not all(np.isfinite(x).all() for x in (new, old, metric)):
        return None
    # For identical frames with X.T S X = I + D, using the overlap as a
    # rotation gives a spurious 2D term in U U.T - I. Use the dual basis
    # of the new frame to recover the actual change of coordinates.
    new_s, old_s = new.T @ metric, old.T @ metric
    gn, go = new_s @ new, old_s @ old
    identity = np.eye(new.shape[1])

    def small(a, limit=tolerance):
        return np.max(abs(a), initial=0.) <= limit

    if refinement:
        if not small(gn-go):
            return None
    elif not (small(gn-identity) and small(go-identity)):
        return None
    try:
        if refinement:
            for gram in (gn, go):
                np.linalg.cholesky(np.asarray((gram+gram.T)*.5, float))
        u = np.linalg.solve(np.asarray(gn, float), np.asarray(new_s @ old, float))
        v = np.linalg.solve(np.asarray(go, float), np.asarray(old_s @ new, float))
    except np.linalg.LinAlgError:
        return None
    if not (small(u @ u.T-identity) and small(v @ v.T-identity) and small(u @ v-identity)):
        return None
    left, _, right = np.linalg.svd(u, full_matrices=False)
    rotation = left @ right
    # Reject a change of subspace even when the polar factor looks good.
    delta = new @ rotation - old
    if small(delta.T @ metric @ delta, tolerance**2):
        return rotation
    return None


def _spin_rotation(new, old, metric, tolerance, info):
    """Check the two frames before extracting an orthogonal gauge."""
    u = _rotation(new, old, metric, tolerance)
    if (u is None and new.shape == old.shape
            and np.finfo(np.longdouble).eps < np.finfo(np.float64).eps):
        # Near-dependent PAOs can yield large coefficients. Cancellation
        # in X.T @ S @ X can fail the gauge test even for matching frames.
        # Re-evaluate the three original defects at the original tolerance.
        new, old, metric = (a.astype(np.longdouble) for a in (new, old, metric))
        u = _rotation(new, old, metric, tolerance)
        if u is not None:
            info['precision_recoveries'] += 1
    if u is None:
        rotation = _dual_frame_rotation(new, old, metric, tolerance)
        if rotation is not None:
            info['dual_frame_recoveries'] = info.get('dual_frame_recoveries', 0)+1
        return rotation
    # Only an accepted frame can reach the polar decomposition. The
    # orthogonal factor rotates amplitudes without scaling their norms.
    left, _, right = np.linalg.svd(np.asarray(u, dtype=np.float64), full_matrices=False)
    return left @ right


def install_open(state, base, tolerance=1e-9, *, polar=True, refine_guess=False):
    """Transport converged high-spin amplitudes only into the numerical solve.

    The alpha PNOs and the beta PNOs plus SOMOs have separate gauges.
    Missing or inconsistent spaces retain the ordinary LMP2 guess.
    """
    from scipy.linalg import block_diag
    info = dict(singles=0, doubles=0, weak=0, fallback=0, precision_recoveries=0,
                dual_frame_recoveries=0, refinement_guesses=0)
    if (not hasattr(base, 'T1') or not isinstance(getattr(base, 'T2', None), dict)
            or not np.array_equal(base.pl.pairs, state.pl.pairs)
            or not np.array_equal(base.strong, state.strong)
            or not np.array_equal(base.so, state.so)
            or not np.allclose(state.orb.C_lmo, getattr(base, '_energy_lmo', base.orb.C_lmo),
                               atol=tolerance, rtol=0.)
            or not np.allclose(state.orb.C_pao, base.orb.C_pao, atol=tolerance, rtol=0.)):
        info['reason'] = 'Missing parent amplitudes or changed orbital frame or pair list'
        return info
    singles = [np.zeros(state.nv(state.pl.ij[x, x])) for x, _ in state.so]

    def rotation(new, old, metric):
        if polar:
            return _spin_rotation(new, host(old), metric, tolerance, info)
        return _rotation(new, host(old), metric, tolerance)

    def guess(new, old, metric):
        arrays = (np.asarray(x, dtype=np.longdouble) for x in (new, host(old), metric))
        return _dual_frame_rotation(*arrays, tolerance, refinement=True)

    for p, (x, y) in enumerate(state.pl.pairs):
        if x > y:
            continue
        if not state.strong[p]:
            info['weak'] += 1
            continue
        pao = state.pao[p]
        restricted = getattr(state, 'somo_domains', None) is not None
        if (not np.array_equal(pao, base.pao[p])
                or restricted != (getattr(base, 'somo_domains', None) is not None)
                or (restricted and not np.array_equal(state.somo_domains[p], base.somo_domains[p]))):
            info['fallback'] += 1
            continue
        metric = state.orb.S_pao[np.ix_(pao, pao)]
        ua = rotation(state.Xa[p], base.Xa[p], metric)
        ns = len(state.somo_domains[p]) if restricted else state.ns
        beta_metric = block_diag(metric, np.eye(ns))
        ub = rotation(state.Xb[p], base.Xb[p], beta_metric)
        if ua is None or ub is None:
            # Keep the failed pair counted even if a useful initial guess
            # exists. The caller must refine the entire root numerically.
            info['fallback'] += 1
            if not (polar and refine_guess):
                continue
            if ua is None:
                ua = guess(state.Xa[p], base.Xa[p], metric)
            if ub is None:
                ub = guess(state.Xb[p], base.Xb[p], beta_metric)
            if ua is None or ub is None:
                continue
            info['refinement_guesses'] += 1
        u = block_diag(ua, ub)
        if x == y:
            for spin in (0, 1):
                i = state.so_index.get((x, spin))
                if i is None:
                    continue
                old = host(base.T1[i]).ravel()
                if old.shape == singles[i].shape and np.isfinite(old).all():
                    singles[i] = u @ old
                    info['singles'] += 1
        for i, j in state.sop_of.get(p, ()):
            if x == y and i > j:
                continue
            if (i, j) not in base.T2:
                continue
            old = host(base.T2[i, j])
            if old.shape != (u.shape[1],)*2 or not np.isfinite(old).all():
                continue
            t = u @ old @ u.T
            state.T2[i, j], state.T2[j, i] = t, -t
            info['doubles'] += 1
    state._gradient_ccsd_initial_t1 = singles
    return info


def install(state, base):
    """Install validated guesses in a detached numerical state only.

    Every call to the CCSD solver still executes its original residual,
    energy convergence and DIIS iterations. Rank/domain changes fall back
    to the original MP2 guess. No derivative follows this initialization.
    """
    report = dict(attempted=True, transported_pairs=0, fallback_pairs=0,
                  transported_singles=0, preserved_weak_pairs=0, convergence_unchanged=True)
    if any(not hasattr(base, name) for name in ('pl', 'pao', 'X', 'T', 'T1')):
        report.update(attempted=False, reason='No previously converged energy amplitudes')
        return report
    for name in ('C_lmo', 'C_pao'):
        if not np.array_equal(host(getattr(state.orb,name)), host(getattr(base.orb,name))):
            report['reason'] = 'Reference orbital frame changed'
            return report
    if not np.array_equal(state.pl.pairs, base.pl.pairs):
        report['reason'] = 'Pair ordering changed'
        return report
    doubles = list(state.T)
    singles = [np.zeros(state.X[state.pl.ij[i,i]].shape[1]) for i in range(state.n)]
    for p, (i,j) in enumerate(state.pl.pairs):
        if not state.strong[p]:
            report['preserved_weak_pairs'] += 1
            continue
        aux = state.pao[p]
        if not np.array_equal(aux, base.pao[p]):
            report['fallback_pairs'] += 1
            continue
        metric = host(state.orb.S_pao[np.ix_(aux,aux)])
        result = rotate_pair(state.X[p], base.X[p], metric, base.T[p])
        if result is None:
            report['fallback_pairs'] += 1
            continue
        doubles[p], rotation = result
        report['transported_pairs'] += 1
        if i == j:
            old = host(base.T1[i]).ravel()
            if old.shape == (rotation.shape[1],) and np.isfinite(old).all():
                singles[i] = rotation @ old
                report['transported_singles'] += 1
    state.T = doubles
    state._gradient_ccsd_initial_t1 = singles
    return report
