"""Quadratic-potential derivatives and time-dependent field partitions on CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.spinor_hessian import molecule
from electrolites import spinor_multipole as sm, x2c_spinor as sp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['cart', 'HeH', 'water', 'LiH', 'H2+'])
def test_field(device, label):
    m = molecule(label)
    opts = dict(light_speed=12., field=(.001, .002, -.003), origin=(.1, -.2, .5),
                qfield=np.arange(-2., 4.)*.0003, conv_tol_grad=1.e-11)
    a = sp.solve(m, **opts)
    b = sp.solve(m, gpu=True, dm0=a.density, **opts)
    assert_allclose(a.e_tot, b.e_tot, atol=1.e-10, rtol=0.)
    assert_allclose(a.gradient(), b.gradient(), atol=1.e-9, rtol=1.e-9)
    assert_allclose(a.hessian(), b.hessian(), atol=3.e-9, rtol=1.e-9)
    u = dict(frequency=[0., .073], damping=.005, density=True)
    cpu = a.multipole(**u)
    gpu = b.multipole(**u)
    for k in ('matrix', 'moments', 'traceless_quadrupole_quadrupole', 'rkb_density'):
        assert isinstance(getattr(gpu, k), device.ndarray)
        if k == 'rkb_density' and not a.paired:
            continue
        assert_allclose(getattr(cpu, k), getattr(gpu, k).get(), atol=1.e-8, rtol=1.e-8)


@pytest.mark.parametrize('model', ['orca7', 'spherical_hf'])
def test_atomic(device, model):
    m = molecule('water')
    a = sp.solve(m, light_speed=12., conv_tol_grad=1.e-11)
    b = sp.solve(m, light_speed=12., gpu=True, dm0=a.density, conv_tol_grad=1.e-11)
    u = dict(frequency=.046, damping=.007, level=2, proatoms=model, block_size=1743)
    x, y = sm.atomic(a, **u), sm.atomic(b, **u)
    assert y['backend'] == 'gpu' and y['proatoms'] == model
    for k in ('charges', 'dipole', 'quadrupole', 'charge_response', 'response', 'analytic'):
        assert_allclose(x[k], y[k], atol=5.e-9, rtol=1.e-8)
