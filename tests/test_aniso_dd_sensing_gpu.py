"""AC sensing on device with finite pulses and optional hyperfine groups."""
import numpy as np
import pytest

from benchmarks.aniso_odmr import Z, nv
from electrolites.aniso_dd_sensing import Magnetometer, Train
from electrolites.aniso_pulsed_odmr import PulsedODMR

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('hyperfine', [False, True])
def test_device_phase_cycle(hyperfine):
    setup = PulsedODMR(nv(.003*Z, hyperfine=hyperfine), 12., (0., .25))
    sensor = Magnetometer(setup, 2786., .0002, .126)
    tr = Train.xy8(1, .126)
    scan = np.linspace(.21, .27, 19)
    cpu, gpu = [sensor.run(tr, 1.9, scan, .5e-6, scan+.2, backend=device, batch_size=7,
                           dephasing_per_us=.012, splits_per_pi=7)
                for device in ('cpu', 'gpu')]
    for name in ['photons', 'opposite', 'contrast', 'before_readout', 'omitted_ratio']:
        np.testing.assert_allclose(getattr(cpu, name), getattr(gpu, name), rtol=0., atol=2.e-9)
