"""Independent master equations and magnetic correlation functions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from electrolites.aniso import KB_CM
from electrolites.magrelax import population


def test_reversible_network():
    rng = np.random.default_rng(4398)
    n, t = 11, 7.
    e = np.sort(15 * rng.random(n))
    w = np.triu(rng.random((n, n)) * (rng.random((n, n)) < .6), 1)
    model = population(e, w, t)
    p, g, v = model.equilibrium, model.generator, model.vectors
    boltzmann = np.exp(-e / (KB_CM * t))
    assert_allclose(p, boltzmann / boltzmann.sum())
    assert_allclose(g.sum(axis=0), 0, atol=1e-14)
    assert_allclose(g @ p, 0, atol=1e-14)
    assert_allclose(g * p, (g * p).T, atol=1e-14)
    assert_allclose(v.T @ v, np.eye(n-1), atol=2e-14)
    assert_allclose(np.linalg.eigvals(-g).real.round(13).min(), 0)
    assert_allclose(model.rates, np.sort(np.linalg.eigvals(-g).real)[1:], rtol=3e-13)
    right = np.sqrt(p[:, None]) * v
    assert_allclose(g @ right, -right * model.rates, atol=1e-14)
    for mask in ([0], [n-1], [4, 9], [2, 0, 2, 8]):
        assert model.gap_rate <= model.cut_bound(mask)
        assert_allclose(model.cut_bound(mask), model.cut_bound(list(set(range(n)) - set(mask))))
    obs = rng.normal(size=n)
    c = model.correlation(obs + 2)
    center = obs - obs @ p
    assert_allclose(c.variance, center**2 @ p)
    assert_allclose(c.debye(0), c.variance)
    for time in [0, .001, .19, 1.34]:
        assert_allclose(c.at(time), center @ expm(time*g) @ (p*center), atol=2e-15)
    assert c.plateau == 0.
    assert 0. < c.integral_time < model.gap_time
    # Solve the driven population equation, independent of mode weights.
    for f in [.003, .9, 19.]:
        response = np.linalg.solve(2j*np.pi*f*np.eye(n) - g, -g @ (p*center))
        assert_allclose(c.debye(f), center @ response, atol=2e-14)


@pytest.mark.parametrize("barrier", [1., 35., 100., 200., 500., 700.])
def test_activated_gap_below_machine_precision(barrier):
    # Two identical wells connected only via the high level.
    p = population([0, 0, barrier], [[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]], 1/KB_CM)
    activated = np.exp(-barrier)
    assert_allclose(p.rates, [activated, 2.+activated], rtol=3e-13, atol=0)
    assert_allclose(p.gap_time, 1./activated, rtol=3e-13)
    assert_allclose(p.correlation([-1, 1, 0]).integral_time, p.gap_time)
    assert p.cut_bound([0]) >= p.gap_rate
    assert p.stationary_count == 1


def test_disconnected_and_dark_mode():
    e = [0, 0, 0, 0]
    p = population(e, [[0, 2, 0, 0], [0]*4, [0, 0, 0, 3], [0]*4], 20)
    assert p.stationary_count == 2 and p.gap_rate == 0 and np.isinf(p.gap_time)
    assert p.cut_bound([0, 1]) == 0
    assert_allclose(p.rates, [4, 6])
    c = p.correlation([-1, -1, 1, 1])
    assert_allclose(c.at(np.array([0, .01, 2.])), 1)
    assert c.plateau == 1 and np.isinf(c.integral_time)
    c = p.correlation([0, 0, -1, 1])
    assert_allclose(c.weights, [0, .5], atol=1e-30)
    assert_allclose(c.integral_time, 1/6)
    empty = population([0, 0], np.zeros((2, 2)), 20)
    assert empty.stationary_count == 2 and empty.gap_rate == 0
    assert_allclose(empty.correlation([1, -1]).at([0, 1]), [1, 1])
    assert_allclose(empty.correlation([1, -1]).debye(1.), 0)
    with pytest.raises(ValueError):
        _ = p.correlation([30]*4).integral_time


def test_two_level_and_rejections():
    model = population([6, 9], [[0, 7], [0, 0]], 10)
    rate = 7 * (1 + np.exp(-3 / (KB_CM * 10)))
    assert_allclose(model.gap_rate, rate)
    assert_allclose(model.cut_bound([0]), rate)
    assert_allclose(model.correlation([0, 3]).debye(rate/(2*np.pi)),
                    9*np.prod(model.equilibrium) / (1+1j))
    for states in ([], [0, 1], [-1], [0.5], [2], [True]):
        with pytest.raises(ValueError):
            model.cut_bound(states)
    for e in ([1], [1, 0], [1, np.nan], [0, 1j], [[1, 2]]):
        with pytest.raises(ValueError):
            population(e, np.zeros((len(e), len(e))), 5.)
    for t in (0, -1, False, np.inf, np.nan):
        with pytest.raises(ValueError):
            population([0, 1], np.zeros((2, 2)), t)
    for w in (np.eye(2), np.zeros(2), [[0, 1], [1, 0]], [[0, -1], [0, 0]]):
        with pytest.raises(ValueError):
            population([0, 1], w, 5.)
    with pytest.raises(ValueError):
        model.correlation([3])
    with pytest.raises(ValueError):
        model.correlation([0, 1]).at(-1)
    with pytest.raises(ValueError):
        model.correlation([0, 1]).debye(-1)
