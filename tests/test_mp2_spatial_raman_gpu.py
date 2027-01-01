"""Device projection, static field sampling and spatial hyper-Raman profiles."""
import numpy as np
import pytest

from benchmarks import mp2_spatial_raman as bench
from benchmarks.mp2_vcd import solve
from benchmarks.spinor_hessian import molecule
from electrolites import mp2_spatial_raman as mr

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label,core', [('HeH', 0), ('cart', 0), ('LiH', 1), ('water', 1)])
@pytest.mark.parametrize('corr', [True, False])
def test_device(label, core, corr):
    mf = solve(molecule(label))
    v = mf.mol.atom_coords()
    z = np.linspace(-.4, 1.5, 31)
    opts = dict(order=2, correlation_only=corr, bond=(0, 1), fractional=True, frozen=core)
    a = mr.kernel(mf, z, [v, -v], **opts)
    b = mr.kernel(mf.to_gpu(), cp.asarray(z), cp.asarray([v, -v]), **opts)
    for k in ('first', 'second'):
        x, y = getattr(a, k), getattr(b, k)
        np.testing.assert_allclose(x.dipole, y.dipole, atol=1.e-8, rtol=1.e-10)
        for key in ('charge', 'density', 'first_moment', 'electrons'):
            left, right = [getattr(q.derivative, key) for q in (x, y)]
            np.testing.assert_allclose(left, right, atol=1.e-8, rtol=1.e-10)


@pytest.mark.parametrize('corr', [True, False])
def test_displaced_host(corr):
    r = bench.check('water', frozen=1, gpu=True, corr=corr)
    assert max(r['first'].values()) < 3.e-8
    assert max(r['second'].values()) < 2.e-7
