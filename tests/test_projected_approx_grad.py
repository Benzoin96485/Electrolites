"""Independent tangent, finite perturbation and native approximate triples controls."""
import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import lib, scf, gto

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('determinant projection requires numba', allow_module_level=True)

from benchmarks import projected_grad as b
from benchmarks import projected_approx_grad as probe
from electrolites import _projected_approx as adj
from electrolites import projected_grad as grad
from electrolites import projected_response as response


@pytest.fixture(scope='module', autouse=True)
def threads():
    with lib.with_omp_threads(1):
        yield


@pytest.mark.parametrize('method', b.APPROX)
@pytest.mark.parametrize('name', ['h6', 'nh2_rohf'])
def test_tangent_and_adjoint(name, method):
    mf, nf = b.fixed.system(name)
    calc = b.fixed.solver(mf, nf, method)
    op = calc._prepare()
    rng = np.random.default_rng(617)
    t, x, y = rng.normal(scale=.052, size=(3, op.layout.rows))
    t[0] = x[0] = 0.
    a = adj.Action(calc, op, t, grad.estimate_krylov(calc))
    with op.workers():
        c, f = op.evaluate(t)
        dx = op.derivative(c, f, x)
        h = 2.e-5
        step = [op.evaluate(t+i*h*x)[1] for i in (-2, -1, 1, 2)]
    assert_allclose(a.f, f, atol=3.e-14, rtol=0)
    assert_allclose(a.j(x[1:, None])[:, 0], dx, atol=3.e-14, rtol=0)
    assert_allclose(dx, b.fd.slope(step, h)[-1], atol=5.e-10, rtol=0)
    z = y[0]*a.energy_row()[:, 0]+a.jt(y[1:, None])[:, 0]
    assert_allclose(y @ dx, z @ x[1:], atol=2.e-13, rtol=0)


@pytest.mark.parametrize('method', b.APPROX)
def test_integral_response(method):
    mf, nf = b.fixed.system('water')
    calc = b.fixed.solve(mf, nf, method)
    assert max(probe.probe(calc).values()) < 5.e-9
    d, p = grad.integral_derivatives(calc)
    assert_allclose([x.trace() for x in d], mf.mol.nelec, atol=5.e-12, rtol=0)
    for y in (p[0], p[2]):
        assert_allclose(y, -y.transpose(2, 1, 0, 3), atol=1.e-11, rtol=0)
    with pytest.raises(ValueError, match='integral_derivatives'):
        grad.make_rdm12s(calc)
    prediction, actual = probe.null_operator(calc)
    assert_allclose(prediction, actual, atol=1.e-10, rtol=0)
    if method == 'ccsdt-4':
        assert abs(actual) < 1.e-11
    else:
        assert abs(actual) > 1.e-5


@pytest.mark.parametrize('name', b.native.SYSTEMS)
def test_cc3_native(name):
    mf, nf = b.fixed.system(name)
    calc = b.fixed.solve(mf, nf, 'cc3')
    records = json.loads(b.native.DATA.read_text())['runs']
    ref = 'UHF' if mf.mol.spin else 'RHF'
    row = records[b.native.key(name, 'cc3', ref, True)]
    r = grad.kernel(calc, tol=1.e-10, z_tol=1.e-11, max_space=6)
    assert r.residual < 1.e-9
    assert_allclose(r.e_tot, row['energy'], atol=3.e-10, rtol=0)
    assert_allclose(r.de, row['gradient'], atol=3.e-9, rtol=0)
    assert_allclose(r.dipole, b.native.dipole(row, 'relaxed'), atol=4.e-8, rtol=0)
    assert_allclose(r.fixed_dipole, b.native.dipole(row), atol=4.e-9, rtol=0)


@pytest.mark.parametrize('name,fit,scf_fit', [('h6_plus', False, False), ('nh2_rohf', True, True)])
def test_all_gradients(name, fit, scf_fit):
    b.check(name, b.APPROX, fit=fit, jfit=scf_fit, differences=True)


@pytest.mark.parametrize('method', ['cc3', 'ccsdt-2'])
def test_scaled_interaction_and_masks(method):
    mf, _ = b.fixed.system('nh2')
    calc = b.fixed.solver(mf, ([0], [0, 6]), method)
    calc.coupling = .58
    calc.conv_tol = 1.e-13
    calc.conv_tol_residual = 1.e-11
    calc.run()
    assert max(probe.probe(calc).values()) < 2.e-9
    d, p = grad.integral_derivatives(calc, with_frozen=False)
    assert p[1].shape == (*d[0].shape, *d[1].shape)
    assert d[0].shape != d[1].shape
    with pytest.raises(NotImplementedError, match='count'):
        grad.kernel(calc)


def test_two_electrons():
    mol = gto.M(atom='H 0 0 0; H .05 0 .94', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    ref = grad.kernel(b.fixed.solve(mf, 0, 'ccsdt'))
    for method in b.APPROX:
        q = grad.kernel(b.fixed.solve(mf, 0, method))
        for k in ('e_tot', 'dipole', 'de'):
            assert_allclose(getattr(q, k), getattr(ref, k), atol=1.e-10, rtol=0)


def test_guards():
    calc = b.fixed.solve(*b.fixed.system('h4'), 'cc3')
    with pytest.raises(ValueError, match='supported methods'):
        response.Krylov(calc)
    for kw in (dict(with_frozen=2), dict(max_space=0), dict(max_cycle=True),
               dict(solver='dense'), dict(max_memory=-1)):
        with pytest.raises(ValueError):
            grad.integral_derivatives(calc, **kw)
    with pytest.raises(RuntimeError, match='GMRES'):
        grad.integral_derivatives(calc, max_cycle=1)
    with pytest.raises(MemoryError):
        grad.kernel(calc, max_memory=.05)
    bad = copy.copy(calc)
    bad.amplitudes = calc.amplitudes+.001
    with pytest.raises(ValueError, match='ground-state'):
        grad.kernel(bad)


@pytest.mark.parametrize('method', b.APPROX)
def test_device(method):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf, nf = b.fixed.system('nh2_rohf')
    args = (mf, nf, method, b.fd.AUX)
    gpu = b.fixed.solve(*args, device='cuda')
    assert grad.estimate_krylov(gpu)['device_mb'] > 0
    a, c = grad.kernel(gpu, tol=1.e-10), grad.kernel(b.fixed.solve(*args), tol=1.e-10)
    assert a.backend == 'cuda'
    for k in ('fixed_dipole', 'dipole', 'de', 'dm1'):
        assert_allclose(getattr(a, k), getattr(c, k), atol=2.e-9, rtol=0)
    if method == 'cc3':
        f, n = b.fixed.system('nh2')
        d = grad.kernel(b.fixed.solve(f.to_gpu(), n, method, device='cuda'), tol=1.e-10)
        e = grad.kernel(b.fixed.solve(f, n, method), tol=1.e-10)
        assert_allclose(d.de, e.de, atol=1.e-8, rtol=0)
