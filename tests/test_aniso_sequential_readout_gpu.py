"""Clocked finite-pulse records on device."""
import numpy as np
import pytest

from benchmarks.aniso_sequential_readout import experiment

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def test_device_acquisition():
    seq = experiment()
    cpu, gpu = [seq.run(.9975, 3.e-7, 192, phase_rad=.3, backend=device, batch_size=7,
                        dephasing_per_us=.012, splits_per_pi=7)
                for device in ('cpu', 'gpu')]
    np.testing.assert_allclose(cpu.photons, gpu.photons, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(cpu.spectrum().amplitude, gpu.spectrum().amplitude,
                               rtol=0., atol=1.e-10)
