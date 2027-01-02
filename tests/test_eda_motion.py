"""Stage physics, spin order, metric transport and independently displaced SCFs."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.eda_motion import case, check, solve
from benchmarks.spinor_hessian import _diff
from electrolites import eda_boundary_motion as boundary
from electrolites import eda_motion as motion


@pytest.mark.parametrize('label,channel,xc,crossing', [
    ('complex', 'total', None, True), ('ions', 'spin', None, True),
    ('chain', 'total', None, True), ('trimer', 'total', None, True),
    ('polarized', 'total', None, False), ('lih', 'beta', None, True),
    ('lih', 'alpha', None, False), ('triplet', 'alpha', None, True),
    ('complex', 'total', 'pbe', True), ('radical', 'spin', 'pbe', True)])
@pytest.mark.parametrize('cp', [False, True])
def test_displaced(label, channel, xc, crossing, cp):
    err, (pauli, orbital, total) = check(label, cp, channel=channel, xc=xc, crossing=crossing)
    assert max(err.values()) < 5.e-7, err
    assert err['sum'] < 1.e-11
    assert err['electrons'] < 1.e-10
    if label == 'ions':
        # Opposite spins in two one-electron fragments require no orthogonalization.
        assert_allclose(pauli, 0., atol=1.e-12)
    if label == 'trimer':
        assert pauli[0] < 0 < orbital[0]
        assert abs(total[0]) < abs(pauli[0])


def reference(label='lih', cp=True):
    mol, frags, kw = case(label)
    return solve(mol, frags, cp, kw)


def test_degenerate_occupied_span():
    # At t=0 the three eigenvalues coincide. Directly normalize
    # independently perturbed fragment columns, then invert the Gram matrix.
    rng = np.random.default_rng(421)
    u = rng.standard_normal((7, 7))
    s = np.eye(7)+u.T @ u
    c = np.linalg.solve(np.linalg.cholesky(s).T, np.eye(7)[:, :3])
    du = rng.standard_normal((7, 3))
    g = rng.standard_normal((7, 7))
    ds = g+g.T

    def direct(t):
        metric = s+t*ds
        x = c+t*du
        y = x/np.sqrt(np.diag(x.T @ metric @ x))
        return y @ y.T, y @ np.linalg.solve(y.T @ metric @ y, y.T)

    dd, expected = _diff(direct, 1.e-5)
    d, p = direct(0.)
    for columns in (c, c[:, ::-1], c @ np.linalg.qr(rng.normal(size=(3, 3)))[0]):
        result = motion._orthogonal(s, ds[None], d, dd[None], columns)[0]
        assert_allclose(result, expected, atol=2.e-10, rtol=0.)
        assert_allclose(result @ s @ p+p @ s @ result+p @ ds @ p, result,
                        rtol=0., atol=2.e-12)


def test_one_solve_and_multiple_projections(monkeypatch):
    from electrolites import _efg_hfc_grad
    mf, res = reference('radical')
    raw = _efg_hfc_grad._response
    seen = []

    def count(*args, **kwargs):
        seen.append(args[0].mol)
        return raw(*args, **kwargs)

    monkeypatch.setattr(_efg_hfc_grad, '_response', count)
    state = motion.response(mf, res)
    assert state.orthogonal.derivative.shape == (2, 6, mf.mol.nao, mf.mol.nao)
    z = [-4., -.1, 0., 1., 2., 4.]
    a, b, s, t = (state.project(z, axis=[.8, -.3, .2], channel=name)
                  for name in ('alpha', 'beta', 'spin', 'total'))
    assert len(seen) == 2  # adduct and He, the single H uses the core eigenproblem
    for name in ('total', 'pauli', 'orbital'):
        for key in ('density', 'charge', 'first_moment', 'electrons'):
            alpha, beta, diff, total = [getattr(getattr(x, name).derivative, key)
                                         for x in (a, b, s, t)]
            assert_allclose(alpha+beta, total, atol=2.e-13)
            assert_allclose(alpha-beta, diff, atol=2.e-13)


def test_balanced_motion_and_spin_flip():
    mf, res = reference('lih', cp=False)
    v = np.random.default_rng(91).normal(size=(3, 2, 3))
    a, b, full = [boundary.kernel(mf, res, (0, 1), v, channel=channel)
                  for channel in ('alpha', 'beta', 'total')]
    for x in (a, b):
        assert_allclose(x.distance_derivative, full.distance_derivative, atol=2.e-12)
        assert_allclose(x.position_derivative, full.position_derivative, atol=2.e-12)
    for key in ('pauli', 'orbital', 'deformation'):
        x, y, z = [getattr(r, key) for r in (a, b, full)]
        assert_allclose(x.derivative.charge+y.derivative.charge, z.derivative.charge, atol=2.e-12)
        assert_allclose(x.dipole+y.dipole, z.dipole, atol=2.e-12)
    assert_allclose(full.pauli.dipole+full.orbital.dipole, full.deformation.dipole, atol=2.e-12)


def test_zero_and_invalid():
    mf, res = reference('complex', cp=False)
    zero = np.zeros((3, 3))
    state = motion.response(mf, res, zero)
    assert_allclose(state.orthogonal.derivative, 0.)
    with pytest.raises(ValueError, match='channel'):
        state.project([0.], channel='unknown')
    malformed = dict(res, dm_orthogonal=res['dm_orthogonal'].copy())
    malformed['dm_orthogonal'][0] += .2
    malformed['dm_orthogonal'][1] -= .2
    with pytest.raises(ValueError, match='orthogonal density'):
        motion.response(mf, malformed, zero)
    with pytest.raises(ValueError, match='nonorthonormal'):
        motion._orthogonal(np.eye(2), np.zeros((1, 2, 2)), np.eye(2), np.zeros((1, 2, 2)),
                           2*np.eye(2))
    with pytest.raises(ValueError, match='linearly dependent'):
        motion._orthogonal(np.eye(2), np.zeros((1, 2, 2)), np.diag([1., 1.e-10]),
                           np.zeros((1, 2, 2)), np.eye(2))
