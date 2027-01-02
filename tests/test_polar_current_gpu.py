"""Device current kernel in coupled static and dynamic odd channels."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.polar_current import CASES, check, mp, solve
from tests.test_polar_current import METHODS, TENSORS

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('xc,spin', CASES)
def test_spectrum(method, xc, spin):
    row = check(method, xc, spin, gpu=True, frequencies=(.14j,))
    for key in (*TENSORS, 'residual'):
        assert row[key] < 2.e-5


def test_dipole_api():
    from electrolites import polar_gpu

    mf = solve('exact', 'tpssh', 1)
    gpu = mf.to_gpu()
    a = polar_gpu.polarizability(gpu, .04, tau='dobson')
    b = mp.polarizability(mf, .04, tau='dobson')['dipole_dipole']
    assert_allclose(a, b, atol=1.e-5, rtol=0.)
