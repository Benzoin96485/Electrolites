"""Branch derivatives, state tracking and angular checks for core-state matrices."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto

from benchmarks import adc_cvs_quadratic as checks
from benchmarks import adc_cvs_vibration as cv
from benchmarks import radc_grad, uadc_grad
from electrolites import adc_cvs_quadratic as quad


def _branch_data():
    h = np.diag([1., 1., 1., 4.])
    a = np.diag([-.4, -.4, .9, 1.])
    a[:3, 3] = a[3, :3] = [1., -.5, .7]
    b = np.array([[.2, .6, .4, -.1], [.6, .2, .5, .9], [.4, .5, .8, .9], [-.1, .9, .9, .7]])
    return h, a, b


def test_nested_degeneracy_and_outside_coupling():
    h, a, b = _branch_data()
    result = quad._branches(h, a, b, 1.e-10, 1.e-10)
    assert_allclose(result.energies, np.diag(h))
    assert_allclose(result.slopes, np.diag(a))
    assert_allclose(result.vectors.T @ result.vectors, np.eye(4), atol=1.e-13)

    def direct(t):
        # Follow the limiting eigenvectors independently on either side.
        energies, u = np.linalg.eigh(h+t*a+.5*t*t*b)
        overlap = abs(result.vectors.T @ u)
        assert np.all(overlap.max(axis=1) > .99)
        return energies[overlap.argmax(axis=1)]

    eps = .001
    # The exact center has an arbitrary basis. Use its energy labels.
    assert_allclose(checks._first(direct, eps), result.slopes, atol=1.e-10, rtol=0.)
    dd = checks._second(lambda t: direct(t) if t else np.diag(h), eps)
    assert_allclose(dd, result.curvatures, atol=2.e-8, rtol=0.)
    assert_allclose(sum(result.curvatures), np.trace(b), atol=1.e-13)


def test_dependence_on_choice_of_moving_frame():
    # Transform by Q exp(tX). The matrix coefficients change. Branch
    # derivatives of a complete effective Hamiltonian stay invariant.
    h, a, b = _branch_data()
    rng = np.random.default_rng(87)
    q = np.linalg.qr(rng.normal(size=h.shape))[0]
    x = rng.normal(size=h.shape)
    x -= x.T.copy()

    def commutator(y):
        return y @ x-x @ y

    target = quad._branches(h, a, b, 1.e-10, 1.e-10)
    moved = (h, a+commutator(h), b+2.*commutator(a)+commutator(commutator(h)))
    result = quad._branches(*(q.T @ y @ q for y in moved), 1.e-10, 1.e-10)
    for name in ('energies', 'slopes', 'curvatures'):
        assert_allclose(getattr(result, name), getattr(target, name), atol=1.e-12, rtol=0.)
    assert_allclose(abs(target.vectors.T @ q @ result.vectors), np.eye(4), atol=1.e-12)


def test_ambiguous_cluster():
    with pytest.raises(ValueError, match='chained'):
        list(quad._clusters(np.array([0., .9, 1.8]), 1.))


@pytest.fixture(scope='module')
def hcn():
    s = cv.scanner(cv.linear(), 'nitrogen', nstates=2, nroots=4)
    return s.quadratic(checks.axes(), step=.008, gradient_check=True)


def test_cylindrical_symmetry_and_mixed_curvature(hcn):
    assert len(hcn.samples) == 16
    assert all(p.indices == (0, 1) and p.overlap > .999 for p in hcn.samples)
    assert all((p.z_residual is not None) == (p.direction < 2) for p in hcn.samples)
    assert_allclose(hcn.linear, 0., atol=1.e-9)
    assert_allclose(hcn.quadratic, hcn.quadratic.swapaxes(0, 1))
    assert_allclose(hcn.quadratic, hcn.quadratic.swapaxes(-1, -2))
    errors = checks._centroid(hcn)
    assert max(errors.values()) < 5.e-8
    for angle in np.arange(0., np.pi, np.pi/11):
        v = np.array([np.cos(angle), np.sin(angle)])
        result = hcn.branches(v, relative=True)
        assert_allclose(result.slopes, 0., atol=1.e-8)
        assert_allclose(result.curvatures, [-.12006483, .00181810], atol=2.e-8)
        mu = result.vectors.T @ hcn.moments([0., 0.])
        assert_allclose(abs(mu[:, :2] @ v), [np.linalg.norm(mu[0]), 0.], atol=2.e-8)
    # Discarding the mixed term at 45 degrees would lose the splitting.
    trace = hcn.quadratic[0, 0]+hcn.quadratic[1, 1]
    assert_allclose(trace, np.eye(2)*np.trace(trace)/2, atol=1.e-8)
    assert np.linalg.norm(hcn.quadratic[0, 1]) > .08


def test_reconstruct_local_matrix_and_moments(hcn):
    q = np.array([.006, -.008])
    h = hcn.matrix(q)
    omega = hcn.matrix(q, relative=True)
    assert_allclose(h-omega, np.eye(2)*(h[0, 0]-omega[0, 0]), atol=1.e-12)
    assert_allclose(np.trace(hcn.matrix([0., 0.]))/2., hcn.point.energy)
    mol = checks._moved(cv.linear(), np.einsum('i,iat->at', q, checks.axes()))
    s = cv.scanner(cv.linear(), 'nitrogen', nstates=2, nroots=4)
    s(cv.linear())
    s(mol)
    assert_allclose(np.linalg.eigvalsh(omega), s.result.energies[:2], atol=2.e-9, rtol=0.)
    mu = hcn.moments(q)
    # A tensor comparison allows an arbitrary basis at the new starting frame.
    assert_allclose((2./3.)*mu.T @ omega @ mu, s.result.strength_tensor,
                    atol=2.e-5, rtol=0.)


def test_slope_tolerance_does_not_depend_on_parameter_length(hcn):
    from dataclasses import replace

    a = np.array([[0., .1], [.1, 0.]])
    b = np.diag([1., 2.])
    model = replace(hcn, linear=np.array([a, -a]), quadratic=np.tile(b, (2, 2, 1, 1)))
    for length in (1., 1.e-9, 3.e4):
        branch = model.branches([length, 0.], relative=True)
        assert_allclose(branch.slopes/length, [-.1, .1], atol=1.e-13)
        assert_allclose(branch.curvatures/length**2, [1.5, 1.5], atol=1.e-13)


def _rotate(a, q):
    es = a._adc_es
    es.U[:, :2] = es.U[:, :2] @ q
    a.U[:, :2] = es.U[:, :2]
    arrays = es.X if isinstance(es.X, (tuple, list)) else (es.X,)
    for x in arrays:
        x[:2] = (q.T @ x[:2].reshape(2, -1)).reshape(x[:2].shape)


def test_center_rotation_and_independent_displaced_signs(hcn, monkeypatch):
    s = cv.scanner(cv.linear(), 'nitrogen', nstates=2, nroots=4)
    original = s._window
    q = np.array([[.8, .6], [.6, -.8]])
    rng = np.random.default_rng(1435)

    def changed(*args):
        a = original(*args)
        _rotate(a, q if s.result is None else np.diag(rng.choice([-1., 1.], 2)))
        return a

    monkeypatch.setattr(s, '_window', changed)
    r = s.quadratic(checks.axes(), step=.008)
    assert r.centroid_hessian is r.reference_hessian is None
    for name in ('excitation', 'linear', 'quadratic'):
        assert_allclose(getattr(r, name), q.T @ getattr(hcn, name) @ q, atol=5.e-9, rtol=0.)
    assert_allclose(r.transition_linear, q.T @ hcn.transition_linear, atol=1.e-9)
    assert all(x.z_residual is None for x in r.samples)
    assert s.result is r.point and s.converged


@pytest.mark.parametrize('name', ['water', 'triplet', 'radical', 'offset'])
def test_single_state_against_gradient_stencil(name):
    mol = uadc_grad.radical() if name in ('radical', 'offset') else radc_grad.water()
    s = cv.scanner(mol, name, fit=name in ('triplet', 'offset'), reference='all-active')
    d = np.zeros((3, 3))
    d[1] = [.2, -.4, 1.]
    q = s.quadratic(d, order=4, step=.004, gradient_check=True)
    control = s.directional(d, order=4, step=.004)
    assert q.point is s.result
    assert_allclose(q.transition_linear[0, 0], control['transition_derivative'], atol=1.e-10)
    assert_allclose(q.centroid_hessian[0, 0], np.sum(control['gradient_derivative']*d), atol=1.e-10)
    assert_allclose(q.branches([1.]).curvatures, np.diag(q.centroid_hessian), atol=3.e-7, rtol=0.)
    assert_allclose(q.branches([-2.]).curvatures, 4*q.branches([1.]).curvatures)
    assert_allclose(q.branches([-2.]).slopes, -2*q.branches([1.]).slopes)


def test_all_cartesian_and_redundant_coordinates():
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.5', basis='sto-3g', verbose=0)
    s = cv.scanner(mol, 'water')
    all_axes = s.quadratic(order=2, step=.002)
    assert all_axes.quadratic.shape == (6, 6, 1, 1)
    assert len(all_axes.samples) == 72
    assert_allclose(all_axes.quadratic[:3]+all_axes.quadratic[3:], 0., atol=2.e-6)
    d = np.zeros((2, 3))
    d[1, 2] = 1.
    part = s.quadratic([d, -d], order=4)
    assert len(part.samples) == 12
    assert_allclose(part.linear[0], -part.linear[1], atol=1.e-9)
    assert_allclose(part.quadratic[0, 0], -part.quadratic[0, 1], atol=2.e-7)


def test_internal_crossing():
    result = checks.crossing()
    assert (result['start'], result['end']) == (4, 2)
    assert result['rotation'] < 1.e-7


@pytest.mark.parametrize('size', [1, 2])
def test_reject_external_crossing(size):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.17', charge=1, spin=1, basis='sto-3g', verbose=0)
    s = cv.scanner(mol, 'radical', index=4 if size == 1 else 2, nstates=size, nroots=6)
    s(mol)
    previous, tracker = s.result, s._tracker
    d = np.array([[0., 0., 0.], [0., 0., 1.]])
    with pytest.raises(RuntimeError, match='crossing'):
        s.quadratic(d, step=.02, order=2)
    assert s.result is previous and s._tracker is tracker and s.converged


def test_failed_trial_keeps_center(monkeypatch):
    s = cv.scanner(radc_grad.water(), 'water')
    s(s.mol)
    center = s.result
    with pytest.raises(RuntimeError, match='overlap'):
        s.quadratic(np.eye(3), min_overlap=1.)
    assert s.converged and s.result is center

    def failure(*args, **kwargs):
        raise ValueError('forced failure')

    monkeypatch.setattr(s, '_trial', failure)
    with pytest.raises(RuntimeError, match='forced failure'):
        s.quadratic(np.eye(3))
    assert s.converged and s.result is center
    with pytest.raises(ValueError, match='forced failure'):
        s(s.mol)
    with pytest.raises(RuntimeError, match='retry'):
        s.quadratic(np.eye(3))


@pytest.mark.parametrize('v', [[], np.zeros((3, 3)), [[1, 2]], np.ones((3, 3))*np.nan,
                              np.ones((3, 3), dtype=bool), np.ones((3, 3))*1j])
def test_invalid_displacement(v):
    s = cv.scanner(radc_grad.water(), 'water')
    with pytest.raises(ValueError, match='direction'):
        s.quadratic(v)
    assert s.result is None


@pytest.mark.parametrize('options', [dict(step=0.), dict(step=np.inf), dict(order=3),
                                    dict(min_overlap=1.1), dict(gradient_check=1)])
def test_invalid_stencil(options):
    s = cv.scanner(radc_grad.water(), 'water')
    with pytest.raises((TypeError, ValueError)):
        s.quadratic(**options)
    assert s.result is None


@pytest.mark.parametrize('bad', [np.ones(3), [1.j, 0.], [True, False], [np.inf, 0.]])
def test_invalid_coordinates(hcn, bad):
    for fn in (hcn.matrix, hcn.moments, hcn.branches):
        with pytest.raises(ValueError, match='coordinate'):
            fn(bad)


def test_invalid_settings(hcn):
    with pytest.raises(TypeError, match='Scanner'):
        quad.kernel(hcn)
    with pytest.raises(ValueError, match='nonzero'):
        hcn.branches([0., 0.])
    with pytest.raises(ValueError, match='energy_tol'):
        hcn.branches([1., 1.], energy_tol=-1.)
    with pytest.raises(ValueError, match='slope_tol'):
        hcn.branches([1., 1.], slope_tol=0.)
    for fn in (hcn.matrix, hcn.branches):
        with pytest.raises(TypeError, match='relative'):
            fn([1., 0.], relative='false')
