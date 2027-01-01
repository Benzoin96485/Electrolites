"""Frequency batches through the device and CPU trace-constrained solve."""
import numpy as np
import pytest

from benchmarks.aniso_cross_effect import model
from electrolites.aniso_dnp import Bath

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('relaxation', ['local', 'eigenstate'])
def test_same_scan(relaxation):
    baths = [Bath(309., .81)]*2+[Bath(4.e5, 100.)]
    s = model(28000., 28042.58, 42.58, 2., baths, scale=28000., separation_nm=[2.5, .5, 1.],
              relaxation=relaxation)
    f = np.linspace(27940., 28100., 401)
    cpu, gpu = [s.steady(f, .5/28000., backend=b, batch_size=101) for b in ['cpu', 'gpu']]
    np.testing.assert_allclose(cpu.electrons, gpu.electrons, atol=1.e-10)
    np.testing.assert_allclose(cpu.nuclear, gpu.nuclear, atol=1.e-10)
    np.testing.assert_allclose(cpu.enhancement, gpu.enhancement, atol=1.e-6)
