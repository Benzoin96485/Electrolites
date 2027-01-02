"""Host and device four-component profiles and independent finite fields."""
import numpy as np
import pytest

from benchmarks import spinor_displacement as bench
from benchmarks.spinor_hessian import molecule
from electrolites import spinor_displacement as sd
from electrolites import x2c_spinor as sp

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label', ['HeH', 'cart', 'H2+'])
def test_device(label):
    z = np.linspace(-5., 5., 257)
    a, b = [sp.solve(molecule(label), light_speed=12., gpu=gpu, conv_tol_grad=1.e-11)
            for gpu in (False, True)]
    assert isinstance(b.rkb_density, cp.ndarray)
    opts = dict(frequency=[.04, -.04], damping=.005, axis=bench.AXIS)
    host, device = [sd.kernel(s, z, **opts) for s in (a, b)]
    for part in ('total', 'large', 'small'):
        x, y = [getattr(r.induced, part) for r in (host, device)]
        for key in ('charge', 'density', 'first_moment', 'electrons'):
            np.testing.assert_allclose(getattr(x, key), getattr(y, key), atol=2.e-9, rtol=0.)
    assert np.max(abs(device.defect)) < 1.e-10


def test_water_planes():
    r = bench.planes('water', 22, gpu=True)
    assert max(r[k] for k in ('large', 'small', 'total', 'moments')) < 2.e-9
