"""Noncommuting midpoint propagators with a retained odd-sized batch."""
import numpy as np
import pytest

from benchmarks.aniso_zulf import benzoquinone

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('pair', [True, False])
def test_transfer(pair):
    s = benzoquinone(pair)
    state = s.singlet(0, 1)
    fields = 1.e-6*np.array([[0., 0., 0.], [1., 0., 10.], [3., 0., 4.], [1., -2., 0.]])
    cpu, gpu = [s.transfer(state, fields, [.02, 0., .013], steps=[97, 1, 33],
                           backend=b, batch_size=31) for b in ('cpu', 'gpu')]
    np.testing.assert_allclose(cpu, gpu, rtol=1.e-10, atol=1.e-11)
