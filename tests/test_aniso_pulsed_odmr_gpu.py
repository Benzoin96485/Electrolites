"""Coherent finite pulses on device."""
import numpy as np
import pytest

from benchmarks.aniso_odmr import nv, X, Y, Z
from electrolites.aniso_pulsed_odmr import Pulse, PulsedODMR

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('hyperfine', [False, True])
def test_device_pulse_clock(hyperfine):
    model = nv(.004*Z+.0003*X, hyperfine=hyperfine, strain=1.4)
    experiment = PulsedODMR(model, 20., [.03, .24], wait_us=8.)
    t = np.arange(43)*.023
    train = [Pulse(.021, .0004), Pulse(.04, .0004, .23, Y), Pulse(t*.01, .0004, np.pi)]
    a, b = [experiment.run(2758., train, [t, t], backend=where, batch_size=17,
                           dephasing_per_us=.1) for where in ('cpu', 'gpu')]
    np.testing.assert_allclose(a.photons, b.photons, rtol=1.e-9, atol=1.e-10)
