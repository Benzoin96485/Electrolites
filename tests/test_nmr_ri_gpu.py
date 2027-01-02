"""GPU/CPU checks of fitted total, pair and natural-orbital shieldings."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import nmr_ri
from tests.test_nmr_ri import RSX, TPSS, parts, solve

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


def _compare(cpu, gpu, spin):
    a, p = parts(cpu, spin)
    b, q = parts(gpu, spin)
    assert b['backend'] == q['backend'] == 'gpu'
    for key in ('total', 'dia', 'para'):
        assert_allclose(a[key], b[key], atol=1.e-4, rtol=1.e-8)
    assert_allclose(p['tensor'], q['tensor'], atol=1.e-4, rtol=1.e-8)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('cavity', ['vacuum', 'gaussian'])
def test_hf(only, spin, cavity):
    cpu, gpu = (nmr_ri.solve(only, spin, cavity, use_gpu) for use_gpu in (False, True))
    _compare(cpu, gpu, spin)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin,xc', [(0, RSX), (1, 'camb3lyp'), (1, TPSS)])
def test_ks(only, spin, xc):
    mf = solve(only, xc, spin)
    _compare(mf, mf.to_gpu(), spin)
