"""Paired spectral derivatives, exact degeneracies and moving EDA boundaries."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from benchmarks.eda_subspace_motion import CASES, check, solve, system
from benchmarks.spinor_hessian import _diff
from electrolites import _eda_subspace as spectral
from electrolites import eda_motion


@pytest.mark.parametrize('cp', [False, True])
@pytest.mark.parametrize('label,opts', CASES)
def test_displaced(cp, label, opts):
    errors, result = check(label, cp, **opts)
    assert max(errors.values()) < 2.e-7, errors
    assert errors['sum'] < 1.e-11
    for group in result.groups:
        assert_allclose(group.profile.derivative.electrons, 0., atol=5.e-12)
        assert group.gap > 0
    if label == 'axial':
        assert any(g.indices == (2, 3) for g in result.groups)
    if label == 'trimer':
        assert len(result.groups) == 1 and result.groups[0].indices == (0, 1, 2)
    if label == 'complex' and opts.get('limit') == 1:
        assert len(result.groups) == 1
        assert np.max(abs(result.unresolved.derivative.charge)) > 1.e-6


def test_splitting_and_congruence():
    # A twofold cluster splits at first order. Choose an arbitrary moving
    # nonorthogonal basis as well as a rotating physical eigenframe.
    rng = np.random.default_rng(67)
    a, b = rng.normal(size=(2, 8, 8))
    basis = a.T @ a+np.eye(8)
    generator = rng.normal(size=(8, 8))
    generator -= generator.T.copy()
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))

    def make(t):
        l = basis+t*b
        u = np.linalg.solve(l, q @ expm(t*generator))
        occ = np.array([.63+.23*t, .63-.17*t, .32-.09*t, 0.])
        spectrum = np.r_[-occ, occ[::-1]]
        mask = np.array([1, 1, 0, 0, 0, 0, 1, 1])
        return (l.T @ l, (u*spectrum) @ u.T, (u*(mask*spectrum)) @ u.T,
                occ[:2].sum())

    s, dm, expected, _ = make(0.)
    ds, dd, change, weight = _diff(make, 2.e-5)
    for rotation in (np.eye(8), np.eye(8)+.07*rng.normal(size=(8, 8))):
        inv = np.linalg.inv(rotation)
        (g,) = spectral._terms('total', np.array([.63, .63, .32]),
                               rotation.T @ s @ rotation, (rotation.T @ ds @ rotation)[None],
                               inv @ dm @ inv.T, (inv @ dd @ inv.T)[None], 1, 1.e-6)
        assert g.indices == (0, 1)
        assert_allclose(g.gap, .31, rtol=0., atol=2.e-14)
        assert_allclose(rotation @ g.density @ rotation.T, expected, atol=2.e-13, rtol=0.)
        assert_allclose(rotation @ g.derivative[0] @ rotation.T, change, atol=2.e-9, rtol=0.)
        assert_allclose(g.weight_derivative, weight, atol=1.e-10, rtol=0.)


def test_full_space_and_empty_spin():
    s = np.eye(2)
    a = np.diag([.05, -.05])
    d = np.diag([.51, -.51])
    (g,) = spectral._terms('alpha', np.array([.51]), s, s[None], d, a[None], None, 0.)
    assert np.isinf(g.gap)
    assert_allclose(g.derivative[0], a, atol=1.e-14)
    assert_allclose(g.weight_derivative, .56, atol=1.e-14)
    m, frags, kw = system('triplet')
    mf, res = solve(m, frags, True, kw)
    state = eda_motion.response(mf, res)
    r = state.project([0.], channel='beta', max_groups=None)
    assert not r.groups
    assert_allclose(r.unresolved.derivative.charge, 0.)


def test_input_rejections():
    m, frags, kw = system('complex')
    mf, res = solve(m, frags, False, kw)
    state = eda_motion.response(mf, res, np.zeros((m.natm, 3)))
    for bad in (-1, .3, True, np.inf):
        with pytest.raises(ValueError, match='max_groups'):
            state.project([0.], max_groups=bad)
    for bad in (-.01, True, np.inf, np.nan):
        with pytest.raises(ValueError, match='degeneracy_tol'):
            state.project([0.], degeneracy_tol=bad)
    with pytest.raises(ValueError, match='spin-resolved'):
        state.project([0.], channel='alpha', max_groups=1)
    x = np.eye(4)
    z = np.zeros((1, 4, 4))
    d = np.diag([.6, .6, -.6, -.6])
    with pytest.raises(ArithmeticError, match='occupations'):
        list(spectral._terms('alpha', np.array([.5]), x, z, d, z, 1, 1.e-7))
    with pytest.raises(ValueError, match='unresolved'):
        list(spectral._terms('alpha', np.array([.6]), x, z, d, z, 1, 1.e-7))
    with pytest.raises(ValueError, match='positive definite'):
        list(spectral._terms('alpha', np.array([.6]), -x, z, d, z, 1, 1.e-7))
