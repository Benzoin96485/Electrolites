"""Full complex electric spinor response on device."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_response as bench
from electrolites import x2c_spinor as sp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['H', 'HeH', 'LiH'])
@pytest.mark.parametrize('negative', [True, False])
def test_response(device, negative, label):
    mol = bench.molecule(label)
    opts = dict(light_speed=12., conv_tol_grad=1.e-11)
    cpu = sp.solve(mol, **opts)
    gpu = sp.solve(mol, gpu=True, dm0=cpu.density, **opts)
    for damping in (0., .02):
        kw = dict(frequency=[0., -.12, .12], negative=negative, damping=damping, density=True)
        a = cpu.response(**kw)
        b = gpu.response(**kw)
        assert isinstance(b.alpha, device.ndarray)
        assert isinstance(b.rkb_density, device.ndarray)
        assert np.max(b.residual) < 1.e-9
        assert_allclose(a.alpha, b.alpha.get(), atol=5.e-8, rtol=1.e-8)
        assert_allclose(a.rkb_density, b.rkb_density.get(), atol=5.e-8, rtol=1.e-8)
