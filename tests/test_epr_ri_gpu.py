"""Fitted London g on unrestricted GPU references."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.epr_ri import AUX, epr, mag
from tests.test_ump2_ri_shielding import B2PLYP, solve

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


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc', [None, B2PLYP, 'camb3lyp', 'pbe'])
def test_fitted(only, xc):
    cpu = solve(only, xc)
    gpu = cpu.to_gpu()
    for soc in ('exact', 'spin-resolved'):
        a, b = (epr.g_tensor(mf, 'giao', soc=soc) for mf in (cpu, gpu))
        for k in a.contributions:
            assert_allclose(a.contributions[k], b.contributions[k], atol=8.e-3, rtol=1.e-7)
    a, b = (epr.hyperfine_soc(mf, atoms=[0]) for mf in (cpu, gpu))
    assert_allclose(a.A, b.A, atol=2.e-5, rtol=1.e-7)
    opts = dict(frozen=1, c_os=1.2, c_ss=.4, auxbasis=AUX, mean_field='relaxed')
    x, y = (mag.g_tensor(mf, **opts) for mf in (cpu, gpu))
    assert_allclose(x.shift_ppm, y.shift_ppm, atol=1.e-2, rtol=1.e-7)


def test_antisymmetric_ri_jk():
    from benchmarks.epr_ri_odd import check

    result = check()
    assert result['max_response'] > .01
    assert result['exchange'] < 1.e-7
    assert result['corrected'] < 1.e-7
