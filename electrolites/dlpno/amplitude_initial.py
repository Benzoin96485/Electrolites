"""PNO gauge transport for numerical initial guesses, never an AD shortcut."""
import numpy as np
from .reverse import primal


def host(x):
    x = primal(x)
    return x.get() if hasattr(x, 'get') else np.asarray(x)


def rotate_pair(new, old, metric, amplitude, *, tolerance=1e-9):
    new, old, metric, amplitude = map(host, (new, old, metric, amplitude))
    if new.shape != old.shape or amplitude.shape != (old.shape[1],)*2:
        return None
    if not all(np.isfinite(x).all() for x in (new, old, metric, amplitude)):
        return None
    identity = np.eye(old.shape[1])
    u = new.T @ metric @ old
    defects = [new.T @ metric @ new-identity, old.T @ metric @ old-identity,
               u @ u.T-identity]
    if any(np.max(abs(d), initial=0.) > tolerance for d in defects):
        return None
    return u @ amplitude @ u.T, u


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
