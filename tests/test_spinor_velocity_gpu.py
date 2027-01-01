"""CUDA checks for full, restricted and spin-constrained current tensors."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_velocity as bench
from benchmarks.spinor_hessian import molecule
from electrolites import x2c_spinor as sp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['cart', 'water', 'HeH', 'LiH', 'H2+'])
def test_covariance(device, label):
    m = molecule(label)
    opts = dict(light_speed=12., field=(.001, -.002, .003),
                qfield=(.001, 0., 0., 0., .0001, 0.), conv_tol_grad=1.e-11)
    cpu = sp.solve(m, **opts)
    gpu = sp.solve(m, gpu=True, dm0=cpu.density, **opts)
    for current in ('dirac', 'commutator'):
        arg = dict(frequency=[.04, -.07], damping=.001, density=True,
                   fixed_axis=bool(m.spin), current=current)
        y = cpu.velocity(**arg)
        z = gpu.velocity(**arg)
        for k in ('velocity', 'velocity_static', 'modified_velocity', 'length_velocity',
                  'velocity_length', 'mixed_static', 'velocity_slope', 'dipole_current',
                  'current_dipole', 'dipole_dipole', 'isotropic', 'rkb_density'):
            v = getattr(z, k)
            assert isinstance(v, device.ndarray)
            assert_allclose(getattr(y, k), v.get(), atol=2.e-8, rtol=2.e-8)
        if m.spin:
            assert_allclose(y.spin_axis, z.spin_axis, atol=1.e-9)
    assert np.max(z.residual) < 1.e-9


@pytest.mark.parametrize('negative', [True, False])
def test_explicit(device, negative):
    row = bench.locked(gpu=True, negative=negative)
    assert max(row[k] for k in ('axis', 'raw', 'comm', 'regular', 'length')) < 1.e-8
    data = bench.check('H', gpu=True, negative=negative)
    assert max(data[k] for k in ('current', 'density', 'modified', 'single', 'mixed')) < 1.e-10
