"""Right and left sparse operators, damped response and analytic derivatives."""
import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import lib

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('projected response requires numba', allow_module_level=True)

from benchmarks import projected_response as bench
from electrolites import _projected_derivatives as pd
from electrolites import _projected_krylov as pk
from electrolites import projected_grad as grad
from electrolites import projected_response as pr


FREQ = [0., .04, .2j, .1+.025j, -.1+.025j, .1-.025j, -.1-.025j]


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.fixture(scope='module')
def small():
    return bench.solve(*bench.system('h4'), 'ccsdt')


@pytest.mark.parametrize('case', ['h6', 'h6_plus'])
@pytest.mark.parametrize('method', ['cisdt', 'ccsdt', 'ccsdtq'])
def test_actions(case, method):
    # Arbitrary amplitudes expose residual-dependent terms hidden at convergence.
    calc = bench.solve(*bench.system(case), method)
    op = calc._prepare()
    ao = calc.mf.mol.intor('int1e_r')
    linear = method == 'cisdt'
    plan = pr.estimate_krylov(calc)
    h, fields, alg = pk.assemble(calc, op, ao, plan, linear)
    matrices, products = pd.assemble(calc, op, ao, linear=linear)
    assert h.shape[0] < op.layout.size
    assert h.nnz <= plan['h_links']
    for mat, ref in zip([h, *fields], matrices):
        assert_allclose(mat.toarray(), ref, atol=1.e-13, rtol=0)
    n = plan['amplitudes']
    rng = np.random.default_rng(513)
    t = np.r_[0., rng.normal(scale=.06, size=n)]
    a = pk.Action(op, t, h, alg)
    q = pr._State()
    q.dipole = np.zeros(3)
    q.lam = rng.normal(size=n)
    a.moments(q, fields)
    left = np.r_[1., q.lam]

    def derivatives(m):
        return pr._ci(m, t, np) if linear else pr._cc(m, t, products)

    f, j, k = derivatives(matrices[0])
    assert_allclose(a.f, f, atol=2.e-13, rtol=0)
    assert_allclose(a.b, j[0], atol=2.e-13, rtol=0)
    x = rng.normal(size=(n, 4))+1j*rng.normal(size=(n, 4))
    for fn, v in [(a.j, j[1:]), (a.jt, j[1:].T), (a.k, k(left))]:
        assert_allclose(pk.apply(fn, x, np), v @ x, atol=2.e-11, rtol=0)
    for i, m in enumerate(matrices[1:]):
        f, j, _ = derivatives(m)
        assert_allclose(q.dipole[i], -left @ f, atol=1.e-12, rtol=0)
        assert_allclose(q.xi[:, i], f[1:], atol=1.e-12, rtol=0)
        assert_allclose(q.eta[i], left @ j, atol=1.e-12, rtol=0)


@pytest.mark.parametrize('case,fit', [('water', None), ('nh2', 'def2-svp-ri'),
                                     ('ch2_rohf', None), ('h6_plus', None)])
@pytest.mark.parametrize('method', ['cisdt', 'ccsdt', 'ccsdtq'])
def test_restarts(case, fit, method):
    calc = bench.solve(*bench.system(case), method, fit)
    q = pr.Krylov(calc, max_space=6, tol=1.e-10)
    r = q.polarizability(FREQ)
    assert r['residual'] <= 1.e-10
    assert r['adjoint_residual'] <= 1.e-10
    assert len(r['iterations']) == 4
    assert min(r['iterations'].values()) > 6
    assert not hasattr(q, 'j') and not hasattr(q, 'k')
    d = pr.Response(calc)
    assert_allclose(q.lam, d.lam, atol=1.e-9, rtol=0)
    assert_allclose(q.dipole, d.dipole, atol=1.e-9, rtol=0)
    assert_allclose(r['alpha'], d.polarizability(FREQ)['alpha'], atol=1.e-8, rtol=0)
    dense = grad.kernel(calc)
    krylov = grad.kernel(calc, solver='krylov', max_space=7, tol=1.e-10)
    for name in ('fixed_dipole', 'dipole', 'dm1', 'de'):
        assert_allclose(getattr(krylov, name), getattr(dense, name), atol=2.e-9, rtol=0)


def test_batch_and_residual():
    # Include a vanishing RHS and a shift exactly equal to a gap.
    j = np.array([[1., .1, -.03], [.4, 1.1, .1], [0., .01, 1.2]])
    b = np.array([[0., .03, 0.], [0., -.5, 7.], [0., .6, 1.]])
    shifts = [.7, .6+.09j, .2]
    x, r, it = pk.solve(np, lambda a: j @ a, b, np.array([.2, .8, 1.1]),
                        shifts, 1.e-11, 3, 3)
    residual = j @ x-x*shifts+b
    assert r <= 1.e-11 and it == 3
    assert_allclose(r, pr._relative(np, residual, b), atol=1.e-15, rtol=0)
    assert_allclose(x[:, 0], 0., atol=0., rtol=0.)
    x, r, it = pk.solve(np, lambda a: j @ a, b*0, j.diagonal(), shifts, 1.e-11, 2, 4)
    assert not x.any() and r == it == 0
    with pytest.raises(RuntimeError, match='residual'):
        pk.solve(np, lambda a: 0.*a, b, j.diagonal(), [0.]*3, 1.e-9, 2, 5)


def test_no_dense_calls(small, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('dense projection')

    monkeypatch.setattr(pd, 'assemble', forbidden)
    monkeypatch.setattr(pr, '_solve', forbidden)
    r = pr.polarizability(small, [.2j, .2+.03j], solver='krylov')
    assert r['solver'] == 'krylov' and r['residual'] < 1.e-9
    q = pr.Krylov(small, max_space=5)
    assert pr.c6(q, npoints=5) > 0.
    assert len(grad.make_rdm12s(small, solver='krylov')[1]) == 3


def test_loose_ci_adjoint():
    c = bench.solve(*bench.system('h4'), 'cisdt')
    c.amplitudes = c.amplitudes+5.e-9
    q = pr.Krylov(c, tol=1.e-11, ground_tol=1.e-6)
    d = pr.Response(c, tol=1.e-11, ground_tol=1.e-6)
    assert q.adjoint_iterations > 0
    assert q.adjoint_residual < 1.e-11
    assert_allclose(q.lam, d.lam, atol=2.e-11, rtol=0)
    assert_allclose(q.polarizability(.1j)['alpha'],
                    d.polarizability(.1j)['alpha'], atol=1.e-10, rtol=0)


def test_checks(small):
    with pytest.raises(ValueError, match='solver'):
        pr.polarizability(small, solver='other')
    with pytest.raises(ValueError, match='solver'):
        grad.make_rdm12s(small, solver=None)
    for kw in (dict(max_space=False), dict(max_space=0), dict(max_cycle=.1),
               dict(max_cycle=0), dict(max_memory=np.inf), dict(tol=0)):
        with pytest.raises(ValueError):
            pr.Krylov(small, **kw)
    with pytest.raises(ValueError, match='fields'):
        pr.estimate_krylov(small, fields=1)
    with pytest.raises(MemoryError, match='Krylov'):
        pr.Krylov(small, max_memory=.01)
    with pytest.raises(RuntimeError, match='GMRES'):
        pr.Krylov(small, max_cycle=1)
    q = copy.copy(small)
    q.amplitudes = small.amplitudes+.01
    with pytest.raises(ValueError, match='ground-state'):
        pr.Krylov(q)


@pytest.mark.parametrize('case,method', [('h6', 'ccsdtq'), ('nh2', 'cisdt'),
                                         ('ch2_rohf', 'ccsdt')])
def test_device(case, method):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf, nf = bench.system(case)
    fit = 'def2-svp-ri' if case == 'ch2_rohf' else None
    calc = bench.solve(mf, nf, method, fit)
    gpu = bench.solve(mf, nf, method, fit, 'cuda')
    q = pr.Krylov(gpu, max_space=8, tol=1.e-10)
    assert 0 < q.estimate['device_mb']
    assert isinstance(q._action.h.data, cp.ndarray)
    assert isinstance(q.xi, cp.ndarray)
    assert_allclose(q.polarizability(FREQ)['alpha'], pr.polarizability(calc, FREQ)['alpha'],
                    atol=2.e-8, rtol=0)
    g = grad.kernel(gpu, solver='krylov', max_space=8, tol=1.e-10)
    assert_allclose(g.de, grad.kernel(calc).de, atol=2.e-9, rtol=0)
    if case == 'nh2':
        parent = bench.solve(mf.to_gpu(), nf, method, fit, 'cuda')
        a = pr.Krylov(parent, tol=1.e-10)
        assert_allclose(a.polarizability(.1j)['alpha'], q.polarizability(.1j)['alpha'],
                        atol=1.e-8, rtol=0)
