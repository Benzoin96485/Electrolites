"""CCSD optical-frequency slopes, with exact and independent CC references."""
import itertools

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import ccsd_slopes as check
from benchmarks.ccsd_quadratic import exact
from electrolites.cc_polarizability import polarizability as alpha
from electrolites.ccsd_quadratic import hyperpolarizability as beta


@pytest.fixture(scope='module')
def tiny():
    return check.two_electrons()


def test_linear_signed_frequencies_and_eom(tiny):
    mc, fci = tiny
    z = .18+.031j
    probes = [0., .15, -.15, .12j, -.12j, z, -z, z.conjugate(), -z.conjugate(), z]
    ans = alpha(mc, probes, derivatives=True, eom=True, tol=1.e-10)
    assert ans['residual'] < 1.e-10
    assert ans['residual'] == max(ans[k] for k in ('first_residual', 'derivative_residual'))
    want = np.array([check.linear_exact(fci, w) for w in probes])
    for k in ('dalpha_dz', 'dalpha_eom_dz'):
        slope = ans[k]
        np.testing.assert_allclose(slope, want, atol=3.e-10, rtol=0.)
        assert np.array_equal(slope, slope.swapaxes(1, 2))
        assert not slope[0].any() and not slope[3].real.any()
        assert np.array_equal(slope[5], -slope[6])
        assert np.array_equal(slope[7], slope[5].conj())
        assert np.array_equal(slope[9], slope[5])
    np.testing.assert_allclose(ans['disotropic_dz'], want.trace(axis1=1, axis2=2)/3, atol=3.e-10)
    scalar = alpha(mc, .1, derivatives=True)
    assert scalar['dalpha_dz'].shape == (3, 3) and np.isrealobj(scalar['dalpha_dz'])
    assert np.ndim(scalar['disotropic_dz']) == 0 and 'dalpha_eom_dz' not in scalar
    assert np.iscomplexobj(alpha(mc, .1j, derivatives=True)['dalpha_dz'])
    static = alpha(mc, eom=True, derivatives=True)
    assert static['derivative_residual'] == 0. and not static['dalpha_dz'].any()
    assert not static['dalpha_eom_dz'].any() and static['disotropic_dz'] == 0.


def test_quadratic_all_leg_combinations(tiny):
    mc, fci = tiny
    pairs = [(0., 0.), (.1, .1), (.1j, .08j), (.12, -.12), (.1, .2),
             (.08+.021j, .05-.014j), (.1+.03j, 0.), (.1+.03j, .1+.03j)]
    ans = beta(mc, pairs, derivatives=True, tol=1.e-10)
    assert ans['residual'] < 1.e-10
    assert ans['residual'] == max(ans[k] for k in ('first_residual', 'second_residual',
                                                   'derivative_residual'))
    for n, (u, v) in enumerate(pairs):
        slopes = check.quadratic_exact(fci, u, v)
        np.testing.assert_allclose(ans['beta'][n], exact(fci, u, v), atol=4.e-10, rtol=0.)
        for key, target in zip(('dbeta_du', 'dbeta_dv'), slopes):
            np.testing.assert_allclose(ans[key][n], target, atol=4.e-10, rtol=0.)
    static = beta(mc, derivatives=True)
    assert static['derivative_residual'] == 0.
    for k in ('dbeta_du', 'dbeta_dv'):
        assert not ans[k][0].any()
        assert abs(ans[k][2].real).max() < 1.e-12
        assert np.isrealobj(static[k])
    for n in (1, 7):
        np.testing.assert_allclose(ans['dbeta_du'][n], ans['dbeta_dv'][n].swapaxes(1, 2),
                                   atol=1.e-10, rtol=0.)
    assert abs(ans['dbeta_dv'][6]).max() > .1  # a nominally DC input still varies


def test_three_leg_permutations(tiny):
    mc, _ = tiny
    u, v = .125+.03125j, .0625-.015625j
    triple = np.array([-u-v, u, v])
    orders = list(itertools.permutations(range(3)))
    probes = np.array([triple[list(order)][1:] for order in orders])
    cases = np.concatenate([probes, -probes, probes.conj(), -probes.conj()])
    ans = beta(mc, cases, derivatives=True, tol=1.e-10)
    assert ans['unique_triples'] == 1
    # In constrained (u,v) coordinates choose zero as the first partial.
    # The freedom to add a common constant drops out of each difference.
    g = [np.zeros((3, 3, 3)), ans['dbeta_du'][0], ans['dbeta_dv'][0]]
    for i, order in enumerate(orders):
        for j, k in enumerate(('dbeta_du', 'dbeta_dv'), 1):
            ref = (g[order[j]]-g[order[0]]).transpose(order)
            for p, x in enumerate((ref, -ref, ref.conj(), -ref.conj())):
                np.testing.assert_allclose(ans[k][6*p+i], x, atol=1.e-13, rtol=0.)
    separate = beta(mc, probes[3], derivatives=True, tol=1.e-10)
    for key in ('beta', 'dbeta_du', 'dbeta_dv'):
        np.testing.assert_allclose(separate[key], ans[key][3], atol=3.e-10, rtol=0.)


def test_resonant_denominators():
    for row in check.poles():
        assert row['residual'] < 1.e-10
        assert max(row['lr'], row['eom'], row['beta']) < 3.e-8
    assert row['beta_max'] > 1.e7 and row['alpha_max'] > 1.e6


def test_small_slopes_at_both_ends(tiny):
    """Cancellation near zero and out on the imaginary frequency axis."""
    mc, fci = tiny
    for z in (1.e-8, 100j):
        a = alpha(mc, z, derivatives=True, eom=True, tol=1.e-10)
        q = beta(mc, (z, z), derivatives=True, tol=1.e-10)
        da, db = check.linear_exact(fci, z), check.quadratic_exact(fci, z, z)
        for k in ('dalpha_dz', 'dalpha_eom_dz'):
            assert abs(a[k]-da).max() < 2.e-7*abs(da).max()
        for t, k in zip(db, ('dbeta_du', 'dbeta_dv')):
            assert abs(q[k]-t).max() < 3.e-7*abs(t).max()


def test_dispersion_by_parts():
    row = check.dispersion(24)
    assert row['exact'] > .1
    assert row['direct_error'] < 3.e-10
    assert row['slope_error'] < 3.e-10


@pytest.mark.parametrize('spin', [0, 1])
def test_determinant_cauchy_integral(spin):
    row = check.determinants(spin)
    assert row['energy'] < 1.e-10 and abs(row['truncation']) > 1.e-6
    assert row['eom'] < 3.e-8
    assert np.max(row['contour']) < 5.e-10*max(1., row['max_beta_slope'])


@pytest.mark.parametrize('kind,fit', [('rhf', False), ('uhf', True), ('rohf', True)])
def test_dc_field_changes_linear_slope(kind, fit):
    r = check.fields(kind, fit, full=False)
    coarse, fine, ext = r['errors']
    assert fine < .27*coarse and ext < 7.e-8*max(1., r['maximum'])


def test_compatibility_and_restart():
    mc = check.model(check.reference('rhf'))
    for method, point, name, key in [
            (alpha, .066+.021j, 'alpha', 'dalpha_dz'),
            (beta, (.066+.021j, 0.), 'beta', 'dbeta_du')]:
        plain = method(mc, point)
        assert key not in plain and 'derivative_residual' not in plain
        # These are two independent response solves. A threaded BLAS
        # reduction need not round identically between calls.
        explicit = method(mc, point, derivatives=False)
        assert explicit.keys() == plain.keys()
        np.testing.assert_allclose(plain[name], explicit[name], rtol=0., atol=3.e-13)
        assert max(plain['residual'], explicit['residual']) < 1.e-7
        a = method(mc, point, derivatives=True)
        b = method(mc, point, derivatives=True, max_space=24, max_cycle=140)
        np.testing.assert_allclose(a[name], plain[name], rtol=0., atol=1.e-11)
        np.testing.assert_allclose(a[key], b[key], rtol=2.e-6, atol=5.e-6)
        assert a['derivative_residual'] > 0.
        for bad in (1, None, 'yes'):
            with pytest.raises(ValueError, match='derivatives'):
                method(mc, point, derivatives=bad)
        with pytest.raises(ValueError, match='max_memory'):
            method(mc, point, max_memory=.001, derivatives=True)
        with pytest.raises(RuntimeError, match='not converged'):
            method(mc, point, max_cycle=1, derivatives=True)
        wrong = mc.copy()
        wrong.l2 = mc.l2*1.2
        with pytest.raises(ValueError, match='Lambda'):
            method(wrong, point, derivatives=True)


def test_singular_and_dark_sources():
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 1.3', basis='sto-3g', verbose=0)).run()
    mc = check.model(mf, frozen=0)
    root = mc.eomee_ccsd_singlet(nroots=1)[0]
    for method, point in ((alpha, root), (beta, (root, 0.)), (beta, (root/2, root/2))):
        with pytest.raises(RuntimeError, match='singular|pole|stagnated'):
            method(mc, point, derivatives=True)
    atom = scf.RHF(gto.M(atom='He 0 0 0', basis='6-31g', verbose=0)).run()
    dark = check.model(atom, frozen=0)
    assert not alpha(dark, .1+.04j, derivatives=True)['dalpha_dz'].any()
    assert not beta(dark, (.02j, .03j), derivatives=True)['dbeta_du'].any()
