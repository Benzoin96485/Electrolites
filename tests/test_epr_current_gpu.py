"""Device checks of both meta-GGA current terms and all gauge origins."""
import pytest
from numpy.testing import assert_allclose

from tests.test_epr_current import CASES, GRID, ORIGIN, epr, reference

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    from electrolites import fastdfj, xc_omega  # noqa: F401
    xc_omega.apply()


@pytest.mark.parametrize('only,xc', CASES)
def test_response(only, xc):
    cpu = reference(only, xc)
    gpu = cpu.to_gpu()
    for origin in ('giao', ORIGIN):
        a, b = (epr.g_tensor(mf, origin) for mf in (cpu, gpu))
        for k in a.contributions:
            assert_allclose(b.contributions[k], a.contributions[k], atol=1.e-2, rtol=1.e-7)
    a, b = (epr.hyperfine_soc(mf, [0]) for mf in (cpu, gpu))
    assert_allclose(b.A, a.A, atol=1.e-5, rtol=1.e-6)
    a, b = (epr.hyperfine_gauge(mf, [0], gauge_2e=True, grid=GRID) for mf in (cpu, gpu))
    assert_allclose(b.A, a.A, atol=1.e-5, rtol=1.e-6)
