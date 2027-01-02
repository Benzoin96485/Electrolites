"""Fitted nuclear response and orbital magnetic response on CUDA."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import vcd_ri_scf as bench
from electrolites import _vcd, vibrations as vib
from tests.test_magnetizability_ri import solve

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
def test_overlap(only, label):
    r = bench.check(only, label, gpu=True)
    assert max(r['apt'], r['aat'], r['hessian']) < 2.e-6
    assert r['adjoint'] < 2.e-8


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('label,xc,moving,tau', [
    ('nh2', 'pbe', False, 'dobson'), ('water', 'camb3lyp', False, 'dobson'),
    ('nh2', 'camb3lyp', True, 'dobson'), ('water', 'tpssh', False, 'ms'),
    ('nh2', 'tpssh', True, 'gi'), ('gaussian', None, False, 'dobson')])
def test_device(only, label, xc, moving, tau):
    if label == 'gaussian':
        cpu, gpu = (solve(only, xc, 1, label, gpu=g) for g in (False, True))
    else:
        cpu = bench.solve(bench._molecule(label), only, xc)
        gpu = cpu.to_gpu()
    before, fit = gpu.make_rdm1().copy(), gpu.with_df
    cderi = fit._cderi
    ref, h = _vcd.response(cpu, True, 1.e-10, 80, tau, moving)
    r, g = _vcd.response(gpu, True, 1.e-10, 80, tau, moving)
    z = vib.vcd_tensors(gpu, tau=tau, grid_response=moving)
    for a in (r, z):
        assert a['backend'] == 'gpu' and a['grid_response'] is moving
        assert max(a['magnetic_residual'], a['response_residual']) < 1.e-8
        for k in ('apt', 'aat'):
            assert_allclose(a[k], ref[k], atol=4.e-6, rtol=0.)
    assert_allclose(g, h, atol=5.e-6, rtol=0.)
    assert gpu.with_df is fit and fit._cderi is cderi
    cp.testing.assert_array_equal(gpu.make_rdm1(), before)
