"""Compare complex quadratic densities and beta on CPU and GPU."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_quadratic as bench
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


@pytest.mark.parametrize('name', ['HeH', 'LiH'])
@pytest.mark.parametrize('negative', [False, True])
def test_response(device, name, negative):
    mol = bench.molecule(name)
    opts = dict(light_speed=12., conv_tol_grad=1.e-11, conv_tol=1.e-13)
    ref = sp.solve(mol, **opts)
    gpu = sp.solve(mol, gpu=True, dm0=ref.density, **opts)
    for f, g in [((0., 0.), 0.), ((.05, .05), 0.), ((-.06, .08), (.02, .01))]:
        kw = dict(frequency=f, damping=g, negative=negative, density=True)
        a, b = ref.quadratic(**kw), gpu.quadratic(**kw)
        assert isinstance(b.beta, device.ndarray)
        assert isinstance(b.rkb_density, device.ndarray)
        assert max(b.residual) < 1.e-8
        assert b.idempotency_error < 1.e-10
        assert_allclose(a.beta, b.beta.get(), atol=1.e-7, rtol=1.e-8)
        assert_allclose(a.rkb_density, b.rkb_density.get(), atol=1.e-7, rtol=1.e-8)
