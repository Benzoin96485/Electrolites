"""Device magnetic and nuclear responses including point and Gaussian C-PCM."""
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, scf

from electrolites import _vcd, td_point_potential as point, vibrations as vib
from test_vcd_response import _molecule

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('xc,spin,surface,tau', [
    (None, 0, 'point', 'dobson'), (None, 1, 'SWIG', 'dobson'),
    ('cam-b3lyp', 1, 'point', 'dobson'), ('cam-b3lyp', 0, None, 'dobson'),
    ('m06l', 0, 'ISWIG', 'dobson'), ('tpss', 1, None, 'dobson'),
    ('tpssh', 0, 'point', 'gi'), ('m06-2x', 0, None, 'dobson'),
    ('hyb_mgga_x_m11,mgga_c_m11', 0, None, 'ms'),
    ('tpss', 0, None, 'ms'), ('tpss', 1, 'point', 'gi')])
def test_device(xc, spin, surface, tau, moving=False):
    mol = _molecule(spin)

    def driver(gpu):
        if xc:
            m = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
            m.grids.level = 3 if 'm06' in xc or 'm11' in xc else 1
            m.small_rho_cutoff = 0.
        else:
            m = (scf.UHF if spin else scf.RHF)(mol)
        if gpu:
            m = m.to_gpu()
        kw = dict(lebedev_order=9, eps=12.)
        if surface == 'point':
            m = point.attach(m, surface_discretization_method='ISWIG', **kw)
        elif surface:
            m = m.PCM()
            m.with_solvent.set(surface_discretization_method=surface, **kw)
        m.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
        assert m.converged
        return m

    ref, h = _vcd.response(driver(False), True, 1.e-10, 80, tau, moving)
    gpu = driver(True)
    before = gpu.make_rdm1().copy()
    r, g = _vcd.response(gpu, True, 1.e-10, 80, tau, moving)
    cp.testing.assert_array_equal(before, gpu.make_rdm1())
    a = vib.vcd_tensors(gpu, tau=tau, grid_response=moving)
    for values in (r, a):
        assert values['backend'] == 'gpu'
        assert values['grid_response'] is moving
        assert max(values['magnetic_residual'], values['response_residual']) < 1.e-8
        for k in ('apt', 'aat'):
            assert_allclose(values[k], ref[k], atol=3.e-6, rtol=0.)
    for k in ('apt', 'aat'):
        assert_allclose(a[k], r[k], atol=1.e-8, rtol=0.)
    assert_allclose(g, h, atol=5.e-6, rtol=0.)


@pytest.mark.parametrize('xc,spin,surface,tau', [
    ('tpss', 1, None, 'gi'), ('cam-b3lyp', 1, 'point', 'dobson'),
    ('m06l', 0, 'ISWIG', 'dobson'), ('tpssh', 0, None, 'ms')])
def test_moving_device(xc, spin, surface, tau):
    test_device(xc, spin, surface, tau, moving=True)
