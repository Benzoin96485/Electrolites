"""Four-component nuclear derivatives on the GPU."""
import pytest
from numpy.testing import assert_allclose
from benchmarks import spinor_hessian as bench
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


@pytest.mark.parametrize('label', ['H2+', 'HeH', 'LiH', 'water', 'cart'])
def test_components(device, label):
    m = bench.molecule(label)
    kw = dict(light_speed=12., field=(.002, -.001, .003), conv_tol_grad=1.e-11)
    ref = sp.solve(m, **kw)
    a = ref.hessian(components=True)
    b = sp.solve(m, dm0=ref.density, gpu=True, **kw).hessian(components=True)
    assert b.response.residual < 1.e-9
    assert isinstance(b.response.rkb_density, device.ndarray)
    for key in ('one', 'interaction', 'metric', 'relaxation', 'total'):
        assert_allclose(getattr(a, key), getattr(b, key), atol=5.e-9, rtol=1.e-9)
    assert_allclose(a.response.dipole, b.response.dipole, atol=1.e-8)
    if ref.paired:
        assert_allclose(a.response.rkb_density, b.response.rkb_density.get(), atol=2.e-8)
