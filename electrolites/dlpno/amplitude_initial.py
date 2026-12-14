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


def install_open(state, base, tolerance=1e-9):
    """Transport converged high-spin amplitudes only into the numerical solve.

    The alpha PNOs and the beta PNOs plus SOMOs have separate gauges.
    Missing or inconsistent spaces retain the ordinary LMP2 guess.
    """
    from scipy.linalg import block_diag
    info = dict(singles=0, doubles=0, weak=0, fallback=0)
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
    for p, (x, y) in enumerate(state.pl.pairs):
        if x > y:
            continue
        if not state.strong[p]:
            info['weak'] += 1
            continue
        pao = state.pao[p]
        if not np.array_equal(pao, base.pao[p]):
            info['fallback'] += 1
            continue
        metric = state.orb.S_pao[np.ix_(pao, pao)]
        ua = _rotation(state.Xa[p], host(base.Xa[p]), metric, tolerance)
        ub = _rotation(state.Xb[p], host(base.Xb[p]),
                       block_diag(metric, np.eye(state.ns)), tolerance)
        if ua is None or ub is None:
            info['fallback'] += 1
            continue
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
