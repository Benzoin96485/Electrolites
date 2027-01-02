"""A100 parity for independent SCF and MP2 fitting bases."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import mp2_ri_motion as bench
from benchmarks import mp2_ri_motion_orca as native
from benchmarks.spinor_hessian import molecule
from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as raman

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method', native.METHODS)
@pytest.mark.parametrize('label,frozen,corr', [('water', 1, False), ('LiH', 1, True),
                                              ('cart', 0, False)])
def test_device(method, label, frozen, corr):
    m = molecule(label)
    mf = native.solve(m, method=method)
    device = mf.to_gpu()
    v = bench.direction(m)
    d = np.array([v, v*.01, v[::-1], v*0.])
    opts = dict(auxbasis=native.PAIR, frozen=frozen, correlation_only=corr)
    z = np.linspace(-.3, 1.6, 19)
    a, b = [md.nuclear(x, y, **opts) for x, y in ((mf, d), (device, cp.asarray(d)))]
    assert isinstance(b.density, cp.ndarray) and isinstance(b.derivative, cp.ndarray)
    assert_allclose(a.density, b.density.get(), atol=2.e-9, rtol=1.e-10)
    assert_allclose(a.derivative, b.derivative.get(), atol=2.e-9, rtol=1.e-10)
    host, gpu = [r.project(z, bond=(0, 1), fractional=True) for r in (a, b)]
    for key in ('charge', 'density', 'electrons', 'first_moment'):
        assert_allclose(getattr(host.derivative, key), getattr(gpu.derivative, key), atol=2.e-9)
    host, gpu = [md.electric(x, z, order=3, **opts) for x in (mf, device)]
    for name in ('reference', 'first', 'second', 'third'):
        for key in ('charge', 'density', 'electrons', 'first_moment'):
            p, q = (getattr(getattr(r, name), key) for r in (host, gpu))
            assert_allclose(p, q, atol=3.e-8, rtol=2.e-10)
    host, gpu = [raman.kernel(x, z, v, order=2, polarization=[.3, 0., .6], bond=(0, 1),
                              fractional=True, **opts) for x in (mf, device)]
    for name in ('first', 'second'):
        left, right = getattr(host, name), getattr(gpu, name)
        assert_allclose(left.dipole, right.dipole, atol=2.e-8)
        assert_allclose(left.derivative.charge, right.derivative.charge, atol=2.e-8)


@pytest.mark.parametrize('method', native.METHODS)
def test_energy(method):
    result = bench.energy('water', method, 1, gpu=True)
    for tag in ('total', 'correlation'):
        assert result[tag]['error'] < 2.e-7
