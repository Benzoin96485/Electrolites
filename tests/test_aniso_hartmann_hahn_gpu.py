"""Repeated exchange and gate contractions on device."""
import numpy as np
import pytest

from benchmarks.aniso_hartmann_hahn import london

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('steps', [None, 32])
def test_exchange_device(steps):
    study = london(np.array([.18, -.27, .14]), readout='finite')
    results = [study.run(np.linspace(.1, 5., 13), 5.88, sequence='-++', cycles=37,
                         detuning_mhz=.1, pulse_mhz=15., retention=.98,
                         wait_us=.13, batch_size=5, backend=device, lab_steps=steps)
               for device in ('cpu', 'gpu')]
    cpu, gpu = results
    if steps:
        np.testing.assert_allclose(cpu.spectator, gpu.spectator, rtol=0., atol=1.e-10)
    for a, b in [(cpu.bright, gpu.bright), (cpu.photons, gpu.photons),
                 (cpu.before.density, gpu.before.density), (cpu.after.density, gpu.after.density),
                 (cpu.reset_bright, gpu.reset_bright)]:
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-10)
