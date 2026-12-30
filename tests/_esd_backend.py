"""Run the same independent oscillator controls on CPU and optional CUDA."""
import pytest


@pytest.fixture(name='spectral_backend', params=['cpu', 'gpu'])
def spectral_backend_fixture(request):
    if request.param == 'gpu':
        cp = pytest.importorskip('cupy')
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip('GPU required')
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip('GPU required')
    return request.param
