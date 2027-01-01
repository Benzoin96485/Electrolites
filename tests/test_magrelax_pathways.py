"""Independent first-passage, path and native UBAR controls."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import expm

from benchmarks import magrelax_pathways as replay
from benchmarks.magrelax_ac import random_model
from electrolites import aniso, magrelax as mr


def test_direct_reversal():
    p = mr.population([0., 5.], [[0., 3.], [0., 0.]], 4.)
    r = mr.pathways(p, 0, [1])
    assert_allclose(r.first_passage_s, [1/p.generator[1, 0], 0])
    assert_allclose(r.frequency, p.equilibrium[1]*3)
    assert r.transition_time_s == 0
    assert r.routes() == (mr.Route((0, 1), r.frequency, 5.),)
    assert r.mean_first_passage_s != pytest.approx(p.gap_time)


@pytest.mark.parametrize('barrier', [3., 100., 700.])
def test_activated_bridge(barrier):
    nu = 23.
    w = np.zeros((3, 3))
    w[:2, 2] = nu
    t = 1/aniso.KB_CM
    p = mr.population([0., 0., barrier], w, t)
    r = mr.pathways(p, 0, 1)
    assert_allclose(r.committor, [0, 1, .5])
    assert_allclose(r.frequency, nu/(4*np.exp(barrier)+2), rtol=2.e-13)
    assert_allclose(r.transition_time_s, 1/(2*nu))
    assert_allclose(r.mean_first_passage_s, (2*np.exp(barrier)+1)/nu, rtol=2.e-13)
    assert_allclose(p.gap_rate, nu*np.exp(-barrier), rtol=2.e-13)
    assert r.routes()[0].states == (0, 2, 1)


def test_fast_internal_edge_survives_committor_roundoff():
    eps = 1.e-280
    w = np.zeros((4, 4))
    w[0, 2] = w[1, 3] = eps
    w[2, 3] = 1.
    p = mr.population(np.zeros(4), w, 1.)
    r = mr.pathways(p, 0, 1)
    assert r.committor[2] == r.committor[3] == .5
    assert_allclose(r.net_current[[2, 3, 1], [0, 2, 3]], eps/8, rtol=1.e-14)
    assert r.routes()[0].states == (0, 2, 3, 1)


def test_disconnected_components():
    w = np.zeros((8, 8))
    w[0, 1] = w[2, 3] = w[4, 5] = w[6, 7] = 4.
    p = mr.population(np.zeros(len(w)), w, 2.)
    r = mr.pathways(p, [0, 2], [1, 4])
    assert_allclose(r.committor, [0., 1., 0., 0., 1., 1., np.nan, np.nan])
    assert_allclose(r.first_passage_s, [.25, 0, np.inf, np.inf, 0, .25, np.inf, np.inf])
    assert r.mean_first_passage_s == np.inf
    assert r.frequency == .5
    assert r.routes() == (mr.Route((0, 1), .5, 0.),)
    r = mr.pathways(p, 0, 7)
    assert np.isnan(r.transition_time_s) and r.frequency == 0
    assert r.routes() == ()


def check_dense(p, a, b):
    """Direct backward equation with absorbing boundary data."""
    n = len(p.equilibrium)
    row = p.generator.T
    interior = np.setdiff1d(np.arange(n), np.r_[a, b])
    q = np.zeros(n)
    q[b] = 1.
    q[interior] = np.linalg.solve(-row[np.ix_(interior, interior)], row[interior] @ q)
    i = np.setdiff1d(np.arange(n), b)
    times = np.zeros(n)
    times[i] = np.linalg.solve(-row[np.ix_(i, i)], np.ones(len(i)))
    result = mr.pathways(p, a, b)
    assert_allclose(result.committor, q, atol=2.e-12)
    assert_allclose(result.first_passage_s, times, rtol=2.e-12)
    assert_allclose(result.mean_first_passage_s, np.average(times[a], weights=p.equilibrium[a]))
    reactive = p.equilibrium*(1-q)*q
    gross = p.generator*(p.equilibrium*(1-q))[None, :]*q[:, None]
    assert_allclose(result.reactive_probability, reactive, atol=1.e-12)
    assert_allclose(result.net_current, np.maximum(gross-gross.T, 0.), atol=1.e-12, rtol=3.e-12)
    assert_allclose(result.frequency, gross[:, a].sum(), rtol=2.e-12)
    assert_allclose(result.transition_time_s, reactive.sum()/result.frequency, rtol=2.e-12)
    div = result.net_current.sum(1)-result.net_current.sum(0)
    assert_allclose(div[interior], 0., atol=1.e-13*result.frequency)
    routes = result.routes(n*n)
    assert_allclose(sum(x.current for x in routes), result.frequency, rtol=2.e-12)
    assert all(x.current >= y.current for x, y in zip(routes, routes[1:]))
    reconstructed = np.zeros_like(result.net_current)
    for path in routes:
        assert path.states[0] in a and path.states[-1] in b
        assert len(set(path.states)) == len(path.states)
        reconstructed[path.states[1:], path.states[:-1]] += path.current
    assert_allclose(reconstructed, result.net_current, atol=2.e-13*result.frequency)
    reverse = mr.pathways(p, b, a)
    assert_allclose(reverse.net_current.T, result.net_current, atol=1.e-14*result.frequency)
    return result


def test_multistate_boundary_and_conductances():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        e = rng.uniform(0., 12., 12)
        p = mr.population(np.sort(e), np.triu(rng.random((12, 12)), 1), 10.)
        check_dense(p, [0, 7], [1, 4, 11])


def test_fe_archive_absorbing_time_propagation():
    for case in json.loads(replay.FE.read_text())['cases']:
        p = mr.population(case['energies_cm'], case['downhill'], case['temperature'])
        mu = np.asarray(case['moment_mu_b'])
        assert np.flatnonzero(mu >= 4.).tolist() == [0]
        assert np.flatnonzero(mu <= -4.).tolist() == [5]
        r = check_dense(p, [0], [5])
        assert_allclose([r.frequency, r.mean_first_passage_s], [case['frequency'], case['mean_s']])
        # Absorb on state 5. Integrate survival probability as an extra
        # dynamical variable and check that the remaining mass vanishes.
        dyn = p.generator.copy()
        dyn[-1] = 1.
        dyn[:, -1] = 0.
        y = expm(dyn*(50*case['mean_s']))[:, 0]
        assert y[:-1].sum() < 1.e-16
        assert_allclose(y[-1], case['mean_s'], rtol=1.e-11)
        assert [x.states for x in r.routes(2)] == [(0, 1, 3, 5), (0, 2, 4, 5)]


def test_magnetic_selection_and_secants():
    model = random_model([0., 0., 3., 4.], 3)
    with pytest.raises(ValueError, match='degenerate'):
        mr.magnetic_pathways(model.rates(5.), .1, direction=[1., 0., 0.])
    with pytest.raises(ValueError, match='direction'):
        mr.magnetic_pathways(model.rates(5.), .1)
    r = model.rates(5., field=[.1, 0., .3])
    axis = r.field/np.linalg.norm(r.field)
    m = axis @ r.magnetic_moments
    threshold = min(m.max(), -m.min())/2
    forward = mr.magnetic_pathways(r, threshold)
    back = mr.magnetic_pathways(r, threshold, direction=-r.field)
    assert_allclose(forward.source, m >= threshold)
    assert_allclose(forward.net_current, back.net_current.T, atol=1.e-13*forward.frequency)
    t = np.array([3., 5., 11.])
    for temp in [t, t[::-1]]:
        assert_allclose(mr.activation_cm(temp, 9.e-10*np.exp(27/(aniso.KB_CM*temp))), [27, 27])


def test_invalid_data():
    pop = mr.population([0., 1.], [[0., 1.], [0., 0.]], 2.)
    for a in ([], [0, 0], [True], -1, 2, 1, 0., [[0]]):
        with pytest.raises(ValueError):
            mr.pathways(pop, a, 1)
    with pytest.raises(TypeError):
        mr.pathways(None, 0, 1)
    with pytest.raises(ValueError):
        mr.pathways(replace(pop, generator=np.triu(pop.generator)), 0, 1)
    with pytest.raises(ArithmeticError):
        mr.pathways(replace(pop, equilibrium=np.array([1., 0.])), 0, 1)
    with pytest.raises(ValueError):
        mr.pathways(pop, 0, 1).routes(0)
    for t, times in [([0, 1], [1, 1]), ([1, 1], [1, 1]), ([2, 1], [0, 2]),
                     ([1, 3, 2], [1, 2, 3]), ([1], [1]), ([1, 2], [1])]:
        with pytest.raises(ValueError):
            mr.activation_cm(t, times)


def test_native_ubar_label_mapping_and_spin_only_limits():
    archive = json.loads(replay.DATA.read_text())
    assert archive['sha256'] == replay.replay()[0]['sha256']
    assert tuple(archive['cases']) == replay.CASES
    models = replay._models()
    for name, row in archive['cases'].items():
        assert row['status'] == 0
        e, m, literal, fixed, mean = replay.compare(row, models)
        assert e < 3.e-6 and m < 1.e-7
        assert fixed < 1.e-7 and mean < 4.e-8
        assert (literal > .5) == ('2+' in row['labels'])
        for left, right, axes, values, average in row['transitions']:
            same = left.split('.')[0] == right.split('.')[0]
            assert axes == ('XYY' if same else 'XYZ')
            absolute = np.linalg.norm(values, axis=1)
            if same:
                assert absolute[2] < 1.e-12
            assert_allclose(absolute.mean(), average, atol=1.e-10)
        if name.startswith('ax'):
            mult = int(name[2])
            # Only the m = +/- 1/2 states differ by one spin projection.
            assert_allclose(row['zeeman'][0][:-1], 3*(np.arange(mult)-(mult-1)/2))
            assert len(row['transitions']) == mult//2
            for i, (left, right, _, values, _) in enumerate(row['transitions'], 1):
                assert (left, right) == (f'1.{i}+', f'1.{i}-')
                expected = np.array([2., 2.1, 0.])*mult/4 if i == mult//2 else np.zeros(3)
                assert_allclose(np.linalg.norm(values, axis=1), expected, atol=1.e-12)
