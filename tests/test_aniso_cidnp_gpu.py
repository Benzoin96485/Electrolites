"""Device elimination of a flexible three-spin radical pair."""
import numpy as np
import pytest

from benchmarks.aniso_cidnp import fad

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def test_flexible_batch_device():
    model = fad(np.linspace(1.3, .68, 28))
    b = np.r_[np.linspace(-.02, .02, 19), 4.7]
    cpu, gpu = [model.profile(b, backend=k, batch_size=19) for k in ('cpu', 'gpu')]
    for key in ('singlet_yield', 'spin', 'escape_yield', 'polarization'):
        np.testing.assert_allclose(getattr(cpu, key), getattr(gpu, key), atol=1.e-9, rtol=1.e-9)
