"""RESP against native grids, independent constrained optimization and analytic limits."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import brentq, minimize
from scipy.spatial.distance import cdist

from benchmarks import resp_linear, resp_orca as bench
from electrolites import chelpg, resp


@pytest.fixture(scope='module')
def states():
    return {}


@pytest.fixture(scope='module')
def data():
    records = json.loads(bench.DATA.read_text())
    assert set(records) == {tag for tag, *_ in bench.cases()}
    return records


@pytest.mark.parametrize('tag,system,opts', [(k, n, o) for k, n, o, _ in bench.cases()])
def test_native(tag, system, opts, states, data):
    if system not in states:
        states[system] = bench.reference(system)
    r = bench.compare(states[system], tag, opts, data[tag])
    assert not r['gpu'] and r['gradient'] < 1.e-10 and r['constraints'] < 1.e-12
    if r['status']:
        assert tag == 'lif-qd' and r['unique'] and r['reproduced'] < 1.e-12
        assert_allclose(r['prediction'], [.831253291, -.831253291], atol=1.e-9, rtol=0)
        return
    assert r['error'] < 8.e-7
    if 'replay' in r:
        assert r['replay'] < 1.e-8 and r['trajectory'] < 5.1e-7
    if tag == 'water-k':
        assert r['error'] > 7.e-7 and r['replay'] < 2.e-9


def test_linear_failure_controls():
    controls = json.loads(resp_linear.DATA.read_text())
    assert set(controls) == {k for k, _ in resp_linear.decks()}
    assert all(k.endswith('-1') for k, v in controls.items() if v['status'])
    assert sum(bool(v['status']) for v in controls.values()) == 8
    assert np.ptp([r['energy'] for r in controls.values()]) < 1.e-11
    for k, v in controls.items():
        if k.endswith('-1') and not v['status']:
            assert abs(v['charges'][0]-.831253291) < 2.e-8
    resp_linear.summary(controls)


def _data(seed=5):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(6, 3)), rng.normal(size=(149, 3)), rng.normal(size=149)


@pytest.mark.parametrize('penalty', ['quadratic', 'hyperbolic'])
@pytest.mark.parametrize('width', [.001, .5])
@pytest.mark.parametrize('seed', [12, 53, 14])
def test_independent_minimum(penalty, width, seed):
    a, p, v = _data(seed)
    r = np.arange(6)*.05
    w = np.array([0., .001, .5, .001, 10., 0.])
    opt = dict(penalty=penalty, reference=r, weights=w, width=width)
    out = resp.fit(a, p, v, -1, **opt, equivalent=[[0, 1]], fixed={2: -.65}, block_size=3)
    assert out['nfree'] == 3
    inv = 1./cdist(p, a)

    def fun(q):
        d, x = q-r, inv @ q-v
        if penalty == 'hyperbolic':
            penalty_value = w @ (np.hypot(d, width)-width)
            derivative = w*d/np.hypot(d, width)
        else:
            penalty_value = (w*d) @ d*.5
            derivative = w*d
        return .5*x @ x+penalty_value, inv.T @ x+derivative

    c = np.array([[1, 1, 1, 1, 1, 1], [1, -1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0.]])
    target = np.array([-1., 0., -.65])
    ref = minimize(fun, np.zeros(6), jac=True,
                   constraints=[dict(type='eq', fun=lambda q: c @ q-target, jac=lambda q: c)],
                   method='SLSQP', options={'ftol': 1.e-12, 'maxiter': 300})
    assert ref.success
    assert_allclose(out['objective'], ref.fun, rtol=0, atol=5.e-11)
    assert_allclose(out['charges'], ref.x, atol=1.e-6, rtol=0)
    g = fun(out['charges'])[1]
    proj = g-c.T @ np.linalg.solve(c @ c.T, c @ g)
    assert np.max(abs(proj)) < 1.e-9


def test_zero_weights_and_free_hydrogen():
    mf = bench.reference('h2co')
    free = resp.kernel(mf, restrain_hydrogens=False, weights=.02)
    manual = resp.kernel(mf, weights=[.02, .02, 0., 0.])
    assert_allclose(free['charges'], manual['charges'], atol=1.e-13)
    assert np.linalg.norm(free['charges']-resp.kernel(mf, weights=.02)['charges']) > .001
    assert_allclose(resp.kernel(mf, weights=0.)['charges'],
                    chelpg.kernel(mf)['charges'], atol=1.e-12)


def test_colocated_sites_regularized():
    sites = [[0., 0., 0.], [0., 0., 0.]]
    p = [[0., .1, 0.], [0., 2., 0.]]
    v = np.array([1., -1.])
    with pytest.raises(ValueError, match='rank deficient'):
        resp.fit(sites, p, v, 1., weights=0.)
    x = resp.fit(sites, p, v, 1., weights=[.1, .2], reference=[.1, -.1])
    target = brentq(lambda t: (t-.1)/np.hypot(t-.1, .1)
                    -2*(1.1-t)/np.hypot(1.1-t, .1), 0., 1.1)
    assert_allclose(x['charges'], [target, 1.-target], atol=1.e-11, rtol=0)
    assert x['iterations'] > 1
    with pytest.raises(RuntimeError, match='converge'):
        resp.fit(sites, p, v, 1., weights=[.1, .2], reference=[.1, -.1], max_cycle=1)


def test_conformers():
    samples = [_data(i) for i in range(3)]
    opt = dict(weights=.037, equivalent=[[4, 5]], fixed={1: .04}, reference=-.2)
    r = resp.fit_conformers(samples, 0., relative_weights=[1, 3, 2], **opt)
    doubled = resp.fit_conformers([samples[i] for i in [0, 1, 2, 1, 2, 1]], 0., **opt)
    assert_allclose(r['charges'], doubled['charges'], rtol=0, atol=1.e-12)
    assert_allclose(r['rms'], doubled['rms'])
    assert r['npoints'] == 447 and r['counts'].tolist() == [149]*3
    for i, (a, p, v) in enumerate(samples):
        q = r['charges']
        assert_allclose(r['dipole'][i], q @ a)
        assert_allclose(r['conformer_rms'][i], np.mean(((1./cdist(p, a)) @ q-v)**2)**.5)
    one = resp.fit_conformers(samples[:1], -1, **opt)
    assert_allclose(one['charges'], resp.fit(*samples[0], -1., **opt)['charges'], atol=1.e-12)


@pytest.mark.parametrize('opt', [dict(width=0.), dict(width=True), dict(width=np.nan),
                                 dict(penalty='linear'), dict(max_cycle=0), dict(max_cycle=2.5),
                                 dict(tol=-1.e-5), dict(weights=-1.), dict(weights=[1]),
                                 dict(weights=False), dict(weights=np.nan), dict(reference=np.inf),
                                 dict(reference=[1, 2, 3])])
def test_guards(opt):
    with pytest.raises(ValueError):
        resp.fit(*_data(), 0., **opt)


def test_conformer_guards():
    a, p, v = _data()
    for samples, w in (([], None), ([(a, p, v)], [0.]),
                       ([(a, p, v), (a[:-1], p, v)], None)):
        with pytest.raises(ValueError):
            resp.fit_conformers(samples, 0., relative_weights=w)


def test_sharp_restraint():
    # With only Armijo damping, a Newton step in this near-linear region
    # can alternate between opposite sides for more than eighty cycles.
    rng = np.random.default_rng(404)
    n = int(rng.integers(4, 17))
    a = rng.normal(size=(n, 3))
    p = rng.normal(size=(203, 3))*1.2+1.
    v = rng.normal(size=len(p))*.05
    w = 10**rng.uniform(-6, .5, n)
    b = 10**rng.uniform(-4, 0)
    ref = rng.normal(size=n)*.2
    r = resp.fit(a, p, v, 1., weights=w, width=b, reference=ref)
    q = r['charges']
    x = 1./cdist(p, a)
    g = x.T @ (x @ q-v)+w*(q-ref)/np.hypot(q-ref, b)
    assert np.ptp(g) < 1.e-9
    assert abs(q.sum()-1.) < 1.e-13
