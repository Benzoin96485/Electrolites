"""Device periodic response with uneven batches and hyperfine mixing."""
import numpy as np
import pytest

from benchmarks.aniso_odmr import nv, X, Y, Z

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('hyperfine', [False, True])
def test_batched_harmonic_solve(hyperfine):
    model = nv(.001*Z+.0007*Y, hyperfine=hyperfine, strain=1.3, dephasing=.7)
    f = np.linspace(2837., 2846., 29)
    cpu, gpu = [model.sweep(f, 5.e-6, X+Y, pump_per_us=1., order=3,
                            backend=backend, batch_size=12) for backend in ('cpu', 'gpu')]
    np.testing.assert_allclose(cpu.contrast, gpu.contrast, atol=3.e-11, rtol=1.e-10)
    np.testing.assert_allclose(cpu.omitted_drive_per_us, gpu.omitted_drive_per_us,
                               rtol=1.e-8, atol=1.e-15)
