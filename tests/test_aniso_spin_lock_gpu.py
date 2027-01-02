"""Compare an optical spin-lock scan across CPU and device paths."""
import numpy as np
import pytest

from benchmarks.aniso_spin_lock import MW, nv

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def test_device_lock_and_ramps():
    sensor = nv()
    rf = np.r_[0., np.linspace(7.47, 7.53, 10)]
    cpu, gpu = [sensor.run(np.arange(11)*1.2, 7.5*MW, rf, 2.e-6, phase_rad=.2,
                           detuning_mhz=.1, ramp_steps=63, rf_steps=41, backend=k,
                           batch_size=5) for k in ('cpu', 'gpu')]
    np.testing.assert_allclose(cpu.density, gpu.density, atol=5.e-10, rtol=0.)
    np.testing.assert_allclose(cpu.photons, gpu.photons, atol=5.e-10, rtol=0.)
