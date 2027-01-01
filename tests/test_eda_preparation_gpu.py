"""Analytic-gradient relaxation on device, compared to host calculations."""
import numpy as np
import pytest
from electrolites.eda_nocv import eda
from test_eda_preparation import FRAGS, reference

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('mode', ['df', 'ks'])
def test_optimize_gpu(mode):
    host = eda(reference(mode), FRAGS, relaxed='optimize')
    trial = host['fragments'][0]['mf_own'].make_rdm1()
    gpu = reference(mode, gpu=True)
    result = eda(gpu, FRAGS, relaxed='optimize', fragment_dm0=[trial, None])
    assert isinstance(result['fragments'][0]['mf_own'].mo_coeff, cp.ndarray)
    a, b = host['optimizations'][0], result['optimizations'][0]
    assert abs(b['gradient']).max() < 3.e-6
    assert abs(host['preparation']-result['preparation']) < 1.e-8
    np.testing.assert_allclose(a['coords'], b['coords'], atol=2.e-6)
    np.testing.assert_allclose(a['initial_gradient'], b['initial_gradient'], atol=1.e-7)
