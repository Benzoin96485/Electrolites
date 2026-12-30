"""Exact local curvature against two-hole CI and analytic orbital slopes."""
import numpy as np
import pytest
from pyscf import gto, scf
from scipy.linalg import expm

from benchmarks.ailft_curvature import generator
from electrolites import ailft_orbital as opt
from test_ailft_orbital import check, independent, molecule


@pytest.mark.parametrize('roots,df,fixed', [('all', False, [2]),
                                            ({1: 7, 0: 11}, False, [2]),
                                            ({1: 7, 0: 11}, True, [0, 2])])
def test_ci_response(roots, df, fixed):
    mf, mo, cols = molecule()
    if df:
        mf = mf.density_fit(auxbasis='weigend')
    weights = [.65, .35]
    p = opt.Problem(mf, mo, cols, 16, roots=roots, core_holes=1,
                    frozen=fixed, weights=weights)
    rng = np.random.default_rng(85)

    def direction():
        k = np.zeros_like(mo)
        k[p._pairs] = rng.standard_normal(len(p.pairs))
        k -= k.T
        return k/np.linalg.norm(np.tril(k, -1))

    u, k = expm(.01*direction()), direction()
    x = p.evaluate(u)
    curve = p.curvature(k, u)
    check(curve.energy, x.energy, 1.e-10)
    check(curve.first, .5*np.vdot(k, x.gradient), 1.e-10)
    check(curve.fixed_ci+curve.response, curve.second)
    check(sum(w*curve.spin_response[s] for s, w in x.average.weights.items()), curve.response)
    if roots == 'all':
        assert curve.response == 0.
    else:
        assert curve.response < -1.

    def energy(t):
        return independent(mf, mo @ u @ expm(t*k), cols, x.average.counts, weights, 1, df)

    def slope(t):
        return .5*np.vdot(k, p.evaluate(u @ expm(t*k)).gradient)

    def from_energy(h):
        return (energy(h)+energy(-h)-2*energy(0.))/h**2

    def from_gradient(h):
        return (slope(h)-slope(-h))/(2*h)

    check((4*from_energy(.0005)-from_energy(.001))/3, curve.second, 1.e-5)
    check((4*from_gradient(.00001)-from_gradient(.00002))/3, curve.second, 2.e-7)


def test_projected_hessian():
    mf, mo, cols = molecule()
    n = mo.shape[1]
    p = opt.Problem(mf, mo, cols, 16, roots={0: 12, 1: 10}, core_holes=1)
    ks = np.array([generator(n, *pair) for pair in [(6, 3), (11, 4), (10, 0)]])
    h = p.projected_hessian(ks)
    check(h, h.T)
    # Polarization must hold for arbitrary real coefficients, including
    # nonunit vectors, at a nonstationary point.
    v = np.array([.26, -.3, .94])
    ray = np.einsum('i,ipq->pq', v, ks)
    check(v @ h @ v, p.curvature(ray).second, 1.e-9)
    eig, u = np.linalg.eigh(h)
    axes = np.einsum('ij,ipq->jpq', u, ks)
    check(p.projected_hessian(axes), np.diag(eig), 1.e-9)
    gauge = expm(.3*generator(n, 6, 8))
    check(p.projected_hessian(gauge.T @ ks @ gauge, gauge), h, 1.e-9)
    with pytest.raises(ValueError, match='orthonormal'):
        p.projected_hessian([ks[0], ks[0]])
    with pytest.raises(ValueError, match='skew'):
        p.curvature(np.eye(n))
    with pytest.raises(ValueError, match='frozen'):
        opt.Problem(mf, mo, cols, 16, frozen=[3]).curvature(ks[0])
    limited = opt.Problem(mf, mo, cols, 16, max_memory=.8)
    limited.evaluate()
    with pytest.raises(MemoryError, match='curvature'):
        limited.curvature(ks[0])


def atomic():
    # One primitive per subshell and exact spherical degeneracies.
    mol = gto.M(atom='S 0 0 0', verbose=0, basis={'S': [[0, [6., 1.]],
                                                       [1, [2.1, 1.]],
                                                       [2, [.52, 1.]]]})
    return scf.RHF(mol), np.eye(9), {'3s': [0], '3p': [1, 2, 3], '3d': list(range(4, 9))}


def test_degenerate_cluster_and_gauge_cancellation():
    mf, mo, cols = atomic()
    p = opt.Problem(mf, mo, cols, 16, roots='valence', core_holes=1, active_rotation=False)
    assert not p.pairs
    k = generator(9, 7, 4)
    curve = p.curvature(k)
    assert min(curve.gap.values()) > .1
    assert curve.fixed_ci > 0. and curve.response < 0.
    check(curve.second, 0., 1.e-7*curve.fixed_ci)
    # All five s-to-d directions are equivalent in an isolated atom.
    h = p.projected_hessian([generator(9, d, 0) for d in cols['3d']])
    check(h, h[0, 0]*np.eye(5), 1.e-10)
    with pytest.raises(opt.LostState, match='gap'):
        opt.Problem(mf, mo, cols, 16, roots={1: 1}, core_holes=1).curvature(k)


def test_half_integer_degenerate_subspaces():
    """Spin counts for d5, and the principal angle for a rotating hole."""
    h = np.diag([-14.]+[-10.]*3+[-1.]*5)
    g = np.zeros((9,)*4)
    x = opt.active_average(h, g, 13, roots='valence', core_holes=1)
    assert x.counts == {2.5: 1, 1.5: 24, .5: 75}
    check(x.dm1, np.diag([2.]*4+[1.]*5))
    for spin in x.counts:
        check(x.gap[spin], 9.)
        check(x.valence_overlap[spin], 1.)

    # For d9 there is a single hole. Rotating one d orbital towards
    # s gives exactly one principal angle despite fivefold degeneracy.
    u = expm(.4*generator(9, 5, 0))
    y = opt.active_average(u.T @ h @ u, g, 17, roots='valence', core_holes=1)
    check(y.valence_overlap[.5], np.cos(.4)**2)
    with pytest.raises(opt.LostState, match='projection'):
        opt.active_average(u.T @ h @ u, g, 17, roots='valence',
                           min_valence=.9, core_holes=1)
