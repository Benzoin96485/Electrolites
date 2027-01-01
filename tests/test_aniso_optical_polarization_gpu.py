"""Device rank checks and steady-state nuclear spin projection."""
import numpy as np
import pytest

from benchmarks.aniso_optical_polarization import nitrogen14, nitrogen15, field

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('factory', [nitrogen14, nitrogen15])
def test_device_polarization(factory):
    model = factory()
    b = field(np.linspace(415., 1090., 21), np.linspace(-.22, .34, 21))
    cpu, gpu = [model.steady(b, np.arange(1., 22.), batch_size=6, backend=k)
                for k in ('cpu', 'gpu')]
    for name in ['ground', 'ground_zero', 'ensemble']:
        a, c = getattr(cpu, name), getattr(gpu, name)
        np.testing.assert_allclose(a.density, c.density, atol=1.e-10)
        np.testing.assert_allclose(a.vector, c.vector, atol=1.e-10)
    np.testing.assert_allclose(cpu.emission_per_us, gpu.emission_per_us, atol=1.e-10)
