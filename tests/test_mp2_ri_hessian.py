"""Force constants with moving fitted integrals and independently scaled pairs."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df
from scipy.linalg import solve

from benchmarks import mp2_ri_hessian as bench
from benchmarks import mp2_ri_motion as ri
from benchmarks.mp2_density_motion import _weights
from electrolites import mp2_hessian as hess
from electrolites import mp2_hyper_raman as hr
from electrolites import mp2_raman as raman
from electrolites._mp2_ri_response import Interactions


@pytest.mark.parametrize('index', (0, -1))
def test_metric_response(index):
    """Resolve d²B, d²M and dX independently, including cross-center terms."""
    m = ri.molecule('water')
    v = ri.direction(m)
    mf = ri.solve(m, method='jk')
    op = Interactions(mf, ri.PAIR, True)
    g = op.build(np.eye(m.nao))[index]
    aux = (op.jk, op.mp2)[index]
    fit = op.fits[index]
    density = g/np.linalg.norm(g)
    d = density.reshape(m.nao**2, -1)
    w = fit.x @ d
    metric = w @ fit.x.T

    def evaluate(t):
        xyz = m.atom_coords()+t*v
        y = m.set_geom_(xyz, unit='Bohr', inplace=False)
        z = aux.set_geom_(xyz, unit='Bohr', inplace=False)
        b = df.incore.aux_e2(y, z).reshape(-1, aux.nao).T
        mat = z.intor('int2c2e')
        x = solve(mat, b, assume_a='pos')
        return 2*np.sum(w*b), -np.sum(metric*mat), x, np.sum((x @ d)*b)

    step = .002
    b, metric_part, x, energy = map(np.asarray, zip(
        *(evaluate(k*step) for k in range(-2, 3)), strict=True))
    dx = np.einsum('i,ipq->pq', _weights(2, 1), x)/step
    relaxation = 2*np.sum((dx @ d)*(aux.intor('int2c2e') @ dx))

    def second(values):
        return _weights(2, 2) @ (values-values[2])/step**2

    def project(h):
        return np.einsum('ix,ijxy,jy', v, h, v)

    bare = project(fit._explicit_second(m, aux, w))
    full = project(fit.curvature(m, aux, density))
    assert abs(second(metric_part)) > .001
    assert abs(relaxation) > .001
    assert_allclose(bare, second(b)+second(metric_part), atol=1.e-7, rtol=0.)
    assert_allclose(full-bare, relaxation, atol=1.e-7, rtol=0.)
    assert_allclose(full, second(energy), atol=1.e-7, rtol=0.)


@pytest.mark.parametrize('model', bench.raman.MODELS)
@pytest.mark.parametrize('label,frozen', [('water', 0), ('water', 1), ('LiH', 1), ('cart', 0)])
def test_energy_and_gradient(model, label, frozen):
    r = bench.check(model, label, frozen)
    assert max(r['energy'], r['translation'], r['asymmetry'], r['residual']) < 1.e-9
    assert r['gradient'] < 2.e-8
    assert r['curvature'] < 3.e-7
    assert r['derivative'] < 2.e-7


@pytest.mark.parametrize('method', ri.METHODS)
def test_operators_and_modes(method):
    m = ri.molecule('water')
    mf = ri.solve(m, method=method)
    kw = dict(auxbasis=ri.PAIR, frozen=1)

    def calc(os, ss):
        return hess.kernel(mf, c_os=os, c_ss=ss, **kw)

    hf = calc(0., 0.)
    a, b = calc(1., 0.), calc(0., 1.)
    scaled = calc(1.2, 1/3)
    for key in ('e_corr', 'gradient', 'hessian'):
        total = hf[key]+1.2*(a[key]-hf[key])+(b[key]-hf[key])/3
        assert_allclose(scaled[key], total, atol=2.e-10, rtol=0.)
    for mod in (raman, hr):
        modes = dict(laser_nm=532., c_os=1.2, c_ss=1/3, **kw)
        analytic = mod.kernel(mf, **modes)
        external = mod.kernel(mf, scaled['hessian'], **modes)
        assert_allclose(analytic['hessian'], scaled['hessian'], atol=1.e-10, rtol=0.)
        for key in ('frequency', 'activity', 'stokes'):
            assert_allclose(analytic[key], external[key], rtol=1.e-10)


def test_guards():
    m = ri.molecule('water')
    mf = ri.solve(m, method='jk')
    with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
        hess.kernel(mf)
    with pytest.raises(ValueError, match='scale factors'):
        hess.gradient(mf, auxbasis='auto', c_ss=1j)
    with pytest.raises(ValueError, match='frozen'):
        hess.kernel(mf, auxbasis='auto', frozen=5)
    mf.max_memory = .1
    with pytest.raises(MemoryError):
        hess.kernel(mf, auxbasis=ri.PAIR)


@pytest.mark.parametrize('model', bench.raman.MODELS)
def test_native_motion(model):
    result = bench.motion(model)
    assert result['energy'] < 3.e-6
    if model in ('ri', 'scs'):
        assert result['gradient'] > 1.e-5
    else:
        assert result['gradient'] < 1.e-8


@pytest.mark.parametrize('model', bench.grad.MODELS)
def test_native_oxygen(model):
    rows = bench.oxygen(model)
    assert max(r['energy'] for r in rows) < 2.e-6
    assert rows[-1]['energy'] < 2.e-7
    if model in ('jk', 'scs', 'all'):
        # These gradients exhibit the same bare exchange discrepancy as
        # the first-derivative controls. Check the diagnostic independently.
        assert min(r['gradient'] for r in rows) > 3.e-5
        assert rows[1]['probe'] < 1.e-8
    else:
        assert max(r['gradient'] for r in rows) < 3.e-8
