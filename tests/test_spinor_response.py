"""Dirac-Coulomb polarizability in the complex and static limits."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_response as bench
from electrolites import spinor_response as sr, x2c_spinor as sp


@pytest.fixture(scope='module')
def reference():
    return sp.solve(bench.molecule('LiH'), light_speed=12., conv_tol_grad=1.e-11)


@pytest.mark.parametrize('negative', [True, False])
@pytest.mark.parametrize('label', ['HeH', 'H', 'LiH', 'water'])
def test_spherical_and_finite(label, negative):
    result = bench.check(label, negative=negative)
    assert result['residual'] < 1.e-11
    assert max(result[k] for k in ('alpha', 'density')) < 1.e-8
    if label == 'H' and negative:
        assert result['one'] < 1.e-10
    if label != 'H' and negative:
        assert max(result['field'], result['field_dm']) < 2.e-7


def test_dark_spin_rotations_and_signed_frequency():
    s = sp.solve(bench.molecule('H'), light_speed=12., conv_tol_grad=1.e-11)
    r = s.response([0., .17, -.17], density=True)
    assert r.nullity.tolist() == [2, 0, 0]
    assert_allclose(r.alpha[0], bench.single(s, 0.), atol=1.e-10)
    assert_allclose(r.alpha[1], bench.single(s, .17), atol=1.e-10)
    assert np.max(abs(r.alpha[1].imag)) > 1.e-6
    assert_allclose(r.alpha[1].conj(), r.alpha[2], atol=1.e-11)
    assert_allclose(r.alpha[1].T, r.alpha[2], atol=1.e-11)
    assert_allclose(r.rkb_density[1].conj().swapaxes(1, 2), r.rkb_density[2], atol=1.e-10)


def test_causality_and_origin(reference):
    q = reference.response([-.19, 0., .19], damping=.004, density=True)
    positive = sr.kernel(reference, .19, damping=.004, origin=(1., -1., 2.))
    assert positive.rkb_density is None
    assert positive.dimension == q.dimension
    assert_allclose(q.alpha[2], positive.alpha, atol=1.e-10, rtol=0.)
    assert_allclose(q.alpha[0], q.alpha[2].conj(), atol=1.e-10)
    assert_allclose(q.alpha[1].imag, 0., atol=1.e-12)
    assert_allclose(q.alpha, q.alpha.swapaxes(1, 2), atol=1.e-10)
    assert np.all(np.linalg.eigvalsh(q.alpha[2].imag) > 0.)
    assert_allclose(q.rkb_density[0], q.rkb_density[2].conj().swapaxes(1, 2), atol=1.e-10)
    # S D1 S D0 + S D0 S D1 = S D1 in the nonorthogonal AO frame.
    inv = np.linalg.inv(reference._system.ao)
    metric = inv.T @ inv
    d, u = reference.rkb_density, q.rkb_density
    assert_allclose(u@metric@d+d@metric@u, u, atol=1.e-10)
    assert_allclose(np.einsum('...ij,ji->...', u, metric), 0., atol=1.e-11)


def test_full_and_frozen(reference):
    full = reference.response()
    fixed = reference.response(negative=False)
    assert full.dimension-fixed.dimension == 4*reference.mol.nao*reference.mol.nelectron
    assert np.max(abs(full.alpha-fixed.alpha)) > 1.e-6
    assert full.stationarity < 1.e-10
    assert full.symmetry_error < 1.e-10


def test_no_electronic_virtuals():
    from pyscf import gto
    s = sp.solve(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    r = s.response([0., .2], negative=False, density=True)
    assert r.dimension == 0
    assert r.alpha.shape == (2, 3, 3)
    assert r.rkb_density.shape == (2, 3, 4, 4)
    assert not np.any(r.alpha)
    assert not np.any(r.rkb_density)


def test_poles():
    h = np.diag([2., 2.])
    rhs = np.array([[1.], [0.]])
    with pytest.raises(ArithmeticError, match='pole'):
        sr._solve(h, 2., rhs)
    x, residual, n = sr._solve(h, 2.+.03j, rhs)
    assert residual < 1.e-13 and n == 0
    assert_allclose(x[0], 2./(4.-(2.+.03j)**2))


@pytest.mark.parametrize('kw', [dict(frequency=True), dict(frequency=.2j), dict(damping=-.1),
                                dict(frequency=[]), dict(frequency=np.nan), dict(frequency=[[.1]]),
                                dict(negative=1), dict(density='no'), dict(origin=(0., 0.)),
                                dict(damping=np.inf), dict(max_memory=-1.)])
def test_validation(reference, kw):
    with pytest.raises((TypeError, ValueError)):
        reference.response(**kw)


def test_budget(reference):
    with pytest.raises(MemoryError, match='response'):
        reference.response(max_memory=.01)
    with pytest.raises(MemoryError, match='response'):
        reference.response(np.zeros(5000), density=True, max_memory=16.)


def test_refine_split_spectrum():
    """Resolve a near-resonant valence pair next to a remote Dirac branch."""
    rng = np.random.default_rng(734)
    h = np.diag(np.r_[-8.e5-np.arange(6), .0803, .0803, .11, .11])
    h[:6, 6:] = rng.standard_normal((6, 4))*.5
    h[6:, :6] = h[:6, 6:].T
    b = rng.standard_normal((10, 9))
    a = sr._shift(h, .08)
    x, residual, nullity = sr._solve(h, .08, b)
    assert nullity == 0
    assert residual < 3.e-11
    assert_allclose(x, np.linalg.solve(a, b), atol=1.e-10, rtol=1.e-11)
    x, err, rank_loss = sr._solve(np.diag([0., 0., 7., 7.]), 0.,
                                  np.array([[0.], [0.], [3.], [2.]]))
    assert rank_loss == 2 and err < 1.e-12
    assert_allclose(x.ravel(), [0., 0., 3./7, 2./7])
