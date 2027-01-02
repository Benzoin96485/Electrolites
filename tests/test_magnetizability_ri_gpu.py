"""A100 checks of both fitted SCF choices and independent complex fields."""
import pytest
from numpy.testing import assert_allclose

from tests.test_magnetizability_ri import check, mag, solve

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
@pytest.mark.parametrize('label', ['water', 'nh2'])
def test_oblique(only, label):
    r = check(only, label=label, gpu=True)
    for key in ('total', 'response', 'explicit', 'rotational', 'shielding'):
        assert r[key] < 1.e-6


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc,spin,pcm', [
    (None, 1, 'gaussian'), ('pbe', 1, 'vacuum'), ('camb3lyp', 0, 'vacuum'),
    ('tpssh', 1, 'vacuum')])
def test_backend(only, xc, spin, pcm):
    cpu = solve(only, xc, spin, pcm)
    gpu = cpu.to_gpu() if pcm == 'vacuum' else solve(only, xc, spin, pcm, gpu=True)
    a, b = mag.magnetizability(cpu), mag.magnetizability(gpu)
    assert b['backend'] == 'gpu' and b['magnetic_residual'] < 1.e-8
    for key in ('explicit', 'response', 'total'):
        assert_allclose(a[key], b[key], atol=2.e-5, rtol=0.)
    a, b = mag.spin_rotation(cpu), mag.spin_rotation(gpu)
    assert_allclose(a['shielding'], b['shielding'], atol=2.e-3, rtol=0.)
    assert_allclose(a['total'], b['total'], atol=2.e-3, rtol=0.)
    a, b = mag.rotational_g(cpu), mag.rotational_g(gpu)
    assert_allclose(a['total'], b['total'], atol=2.e-5, rtol=0.)
