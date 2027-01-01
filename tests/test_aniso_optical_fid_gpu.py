"""Batched matrix exponentials and dark time stepping on the device."""
import numpy as np
import pytest

from benchmarks.aniso_optical_polarization import nitrogen14, nitrogen15, field
from electrolites.aniso_optical_fid import OpticalFID

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('factory', [nitrogen14, nitrogen15])
def test_device_counts_and_wait(factory):
    model = factory()
    b = field([430., 520., 560.], [-.3, 1., .7])
    sequence = OpticalFID(model, 8., 3., (.003, .35), wait_us=.29, readout_per_us=12.)
    for t in (np.linspace(.01, 50., 103), [1., 0., .1]):
        cpu, gpu = [sequence.run(b, t, pump_field_t=b[0], backend=name, batch_size=2)
                    for name in ('cpu', 'gpu')]
        np.testing.assert_allclose(cpu.prepared.ensemble.vector, gpu.prepared.ensemble.vector,
                                   rtol=0., atol=2.e-10)
        np.testing.assert_allclose(cpu.shelf_probability, gpu.shelf_probability,
                                   rtol=0., atol=1.e-10)
        np.testing.assert_allclose(cpu.photons, gpu.photons, rtol=0., atol=3.e-9)
