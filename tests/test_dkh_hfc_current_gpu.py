"""Meta-GGA DKH current response with direct and fitted exchange on CUDA."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.dkh_hfc_current import CASES, grad
from electrolites import dkh_hfc

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    from electrolites import fastdfj, xc_omega  # noqa: F401
    xc_omega.apply()


@pytest.mark.parametrize('label', ['tpss', 'tpssh', 'r2scan', 'fixed', 'ief'])
def test_device(label):
    params = dict(CASES[label])
    moving = params.pop('moving', True)
    params.pop('h', None)
    host = grad.solve(**params)
    dev = host.to_gpu()
    assert isinstance(dev.mo_coeff, cp.ndarray)
    opts = dict(atoms=[0, 2], conv_tol=1.e-11)
    direction = dict(directions=grad.sc.ref.DIRECTION, grid_response=moving)
    for fn, kw, prefix in [(dkh_hfc.analyze, {}, ''), (dkh_hfc.gradients, direction, 'd')]:
        cpu = fn(host, **kw, **opts)
        gpu = fn(dev, **kw, **opts)
        assert gpu['backend'] == 'gpu' and gpu['response_residual'] < 1.e-8
        for key in grad.KEYS:
            assert_allclose(gpu[prefix+key], cpu[prefix+key], atol=2.e-5, rtol=1.e-6)
