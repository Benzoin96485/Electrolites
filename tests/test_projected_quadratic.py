"""Electric response with three independent Cartesian and frequency labels."""

import copy
import itertools

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import lib

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('projected response requires numba', allow_module_level=True)

from benchmarks import projected_response as bench
from benchmarks._projected_quadratic_reference import Cluster, Spectrum
from benchmarks.projected_quadratic import DIRECTIONS, contract, stencil
from electrolites import projected_quadratic as q
from electrolites import projected_response as pr

KEYS = ('beta', 'dbeta_du', 'dbeta_dv')
PAIR = (.0625+.015625j, -.03125+.0078125j)


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.fixture(scope='module')
def small():
    return bench.solve(*bench.system('h3'), 'ccsdt')


@pytest.mark.parametrize('case,method', [('h4', 'cisdt'), ('h3', 'ccsdt'),
                                         ('water', 'ccsdtq')])
def test_spectrum(case, method):
    mf, nf = bench.system(case)
    ref = Spectrum(bench.Full(mf, nf), 3 if method == 'cisdt' else None)
    solver = q.Quadratic(bench.solve(mf, nf, method), tol=1.e-11, max_space=10)
    freq = [(0., 0.), (.03, .03), (.04, -.04), (.06, 0.), (.02j, .09j), PAIR]
    data = solver.hyperpolarizability(freq, derivatives=True)
    assert data['residual'] < 1.e-11
    assert_allclose(data['output_frequency'], np.sum(freq, axis=1))
    assert data['beta'].shape == (len(freq), 3, 3, 3)
    for n, z in enumerate(freq):
        for k, v in zip(KEYS, ref.beta(*z)):
            assert_allclose(data[k][n], v, atol=2.e-9, rtol=2.e-10)
    assert_allclose(data['dbeta_du'][0], 0., atol=0.)
    assert_allclose(data['dbeta_dv'][0], 0., atol=0.)
    assert_allclose(data['dbeta_du'][1], data['dbeta_dv'][1].swapaxes(1, 2), atol=1.e-10)
    assert_allclose(data['beta'][3], data['beta'][3].swapaxes(0, 1), atol=1.e-10)


@pytest.mark.parametrize('case,method,fit', [('nh2', 'ccsdtq', None),
                                              ('ch2_rohf', 'ccsdt', 'def2-svp-ri'),
                                              ('h6', 'ccsdtq', 'def2-svp-ri')])
def test_second_order_state(case, method, fit):
    mf, nf = bench.system(case)
    calc = bench.solve(mf, nf, method, fit)
    full = bench.Full(mf, nf, fit)
    p = 4 if method == 'ccsdtq' else 3
    assert full.ref.rank.max() > p
    ref = Cluster(full, p)
    u, v = PAIR
    ans = q.hyperpolarizability(calc, PAIR, derivatives=True, tol=1.e-11)
    assert_allclose(ans['beta'], ref.beta(u, v), atol=2.e-9, rtol=0)

    def value(a, b):
        return ref.beta(a, b, DIRECTIONS).item()

    du = stencil(lambda z: value(z, v), u, 1.e-4)
    dv = stencil(lambda z: value(u, z), v, 1.e-4j)
    assert_allclose(contract(ans['dbeta_du']), du, atol=5.e-8, rtol=0)
    assert_allclose(contract(ans['dbeta_dv']), dv, atol=5.e-8, rtol=0)


def test_biased_linear_response():
    """A static second leg is a field derivative of an independent linear tensor."""
    mf, nf = bench.system('nh2')
    calc = bench.solve(mf, nf, 'ccsdt')
    full = bench.Full(mf, nf)
    u = PAIR[0]
    d = DIRECTIONS[0]
    value = q.hyperpolarizability(calc, (u, 0.), tol=1.e-11)['beta']
    fd = stencil(lambda h: Cluster(full, 3, h*d).linear(u), 0., 1.e-4)
    assert_allclose(value @ d, fd, atol=1.e-8, rtol=0)


def test_permutations(small):
    ref = Spectrum(bench.Full(small.mf))
    u, v = PAIR
    triples = np.array(list(itertools.permutations((-u-v, u, v))))
    inputs = np.vstack([a[:, 1:] for a in (triples, -triples, triples.conj(), -triples.conj())])
    data = q.hyperpolarizability(small, inputs, derivatives=True, tol=1.e-11)
    assert data['unique_triples'] == 1
    for n, z in enumerate(inputs):
        for k, v in zip(KEYS, ref.beta(*z)):
            assert_allclose(data[k][n], v, atol=1.e-9, rtol=1.e-10)


def test_dtype_and_optional_slopes(small):
    solver = q.Quadratic(small)
    b = solver.hyperpolarizability((.04, -.05))
    assert np.isrealobj(b['beta']) and b['beta'].shape == (3,)*3
    assert 'dbeta_du' not in b
    d = solver.hyperpolarizability((.04, -.05), derivatives=True)
    assert np.isrealobj(d['dbeta_du'])
    assert_allclose(d['beta'], b['beta'], atol=1.e-11, rtol=0)
    c = solver.hyperpolarizability([[.04j, .03j]], derivatives=True)
    assert np.isrealobj(c['beta']) and c['beta'].shape == (1, 3, 3, 3)
    assert np.iscomplexobj(c['dbeta_du'])
    assert_allclose(c['dbeta_du'].real, 0., atol=2.e-10)
    assert abs(c['dbeta_du'].imag).max() > .01


def test_linear_quadrants_and_pole(small):
    ref = Spectrum(bench.Full(small.mf))
    pole = ref.gaps[np.argmax(np.linalg.norm(ref.mu, axis=0))]
    z = pole+.01j
    freq = [0., .04, -.04, .08j, -.08j, z, -z, z.conjugate(), -z.conjugate()]
    r = q.polarizability_derivative(small, freq, tol=1.e-11)
    for i, w in enumerate(freq):
        a, da = ref.linear(w)
        assert_allclose(r['alpha'][i], a, atol=1.e-9, rtol=2.e-9)
        assert_allclose(r['dalpha_dz'][i], da, atol=2.e-9, rtol=2.e-9)
    assert np.isrealobj(q.polarizability_derivative(small, .02)['dalpha_dz'])
    u, v = z/2, z/2
    b = q.hyperpolarizability(small, (u, v), derivatives=True, tol=1.e-11)
    for k, t in zip(KEYS, ref.beta(u, v)):
        assert_allclose(b[k], t, atol=2.e-8, rtol=2.e-8)


def test_inputs_and_limits(small, monkeypatch):
    with pytest.raises(TypeError):
        q.estimate(small.mf)
    with pytest.raises(MemoryError, match='Krylov'):
        q.Quadratic(small, max_memory=.001)
    with pytest.raises(RuntimeError, match='GMRES'):
        q.Quadratic(small, max_cycle=1)
    with pytest.raises(ValueError, match='max_space'):
        q.estimate(small, max_space=-1)
    with pytest.raises(ValueError, match='ground-state'):
        bad = copy.copy(small)
        bad.amplitudes = small.amplitudes+.01
        q.Quadratic(bad)
    other = bench.solver(*bench.system('h4'), 'cc3')
    with pytest.raises(ValueError, match='supported'):
        q.Quadratic(other)
    assert q.estimate(small)['host_mb'] > pr.estimate_krylov(small)['host_mb']
    monkeypatch.setattr(pr, '_solve', lambda *a, **kw: pytest.fail('dense solve'))
    solver = q.Quadratic(small, max_space=4)
    for pair in (0., [1.], [1., 2., 3.], [np.inf, 2.], [1.e308, 1.e308],
                 [], [[1., np.nan]], [True, False], ['x', 'y']):
        with pytest.raises(ValueError):
            solver.hyperpolarizability(pair)
    with pytest.raises(ValueError):
        solver.hyperpolarizability(PAIR, derivatives=1)
    with pytest.raises(ValueError):
        solver.polarizability_derivative([[0.]])
    r = solver.hyperpolarizability(PAIR, derivatives=True)
    assert r['residual'] <= 1.e-9 and max(r['iterations'].values()) > 4


@pytest.mark.parametrize('case,method', [('h4', 'cisdt'), ('ch2_rohf', 'ccsdt'), ('nh2', 'ccsdtq')])
def test_device(case, method):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf, nf = bench.system(case)
    opts = {}
    for device in ('cpu', 'cuda'):
        model = bench.solve(mf, nf, method, 'def2-svp-ri', device)
        solver = q.Quadratic(model, tol=1.e-10)
        assert isinstance(solver.lam, np.ndarray if device == 'cpu' else cp.ndarray)
        out = solver.hyperpolarizability([PAIR, (0., 0.)], derivatives=True)
        a = solver.polarizability_derivative(PAIR[0])
        assert out['backend'] == device
        opts[device] = {**out, **a}
    for key in (*KEYS, 'alpha', 'dalpha_dz'):
        assert_allclose(opts['cpu'][key], opts['cuda'][key], atol=1.e-8, rtol=2.e-9)
