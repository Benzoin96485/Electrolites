"""CPU/GPU agreement for fitted nuclear spin response and finite moments."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import nmr_ri
from electrolites import nmr
from tests.test_nmr_ri_ssc import RSX, TPSS, WEIGHTS, solve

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


def _compare(cpu, gpu):
    pairs = [(0, 1), (1, 0), (2, 1)]
    a, b = (nmr.spin_spin(mf, pairs, magnetization=WEIGHTS, max_rhs=6) for mf in (cpu, gpu))
    assert b['backend'] == 'gpu'
    assert_allclose(a['magnetization_exponents'], b['magnetization_exponents'])
    for term in a['K']:
        assert_allclose(a['K'][term], b['K'][term], atol=2.e-5, rtol=2.e-6)
        assert_allclose(b['K'][term][0], b['K'][term][1].T, atol=2.e-7, rtol=2.e-7)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('cavity', ['vacuum', 'gaussian'])
def test_hf(only, spin, cavity):
    _compare(*(nmr_ri.solve(only, spin, cavity, gpu) for gpu in (False, True)))


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin', [(RSX, 0), (TPSS, 1), ('camb3lyp', 1), ('pbe', 1)])
def test_ks(only, xc, spin):
    mf = solve(only, xc, spin)
    _compare(mf, mf.to_gpu())
