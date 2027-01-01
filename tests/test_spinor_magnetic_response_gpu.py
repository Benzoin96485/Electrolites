"""CUDA stationary and damped magnetic response against independent RPA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_magnetic_response as ref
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


@pytest.mark.parametrize('key', ['H', 'LiH', 'HeH', 'water'])
@pytest.mark.parametrize('negative', [True, False])
def test_rpa(device, key, negative):
    v = ref.check(key, gpu=True, negative=negative, exponent=4.7,
                  displacement=key=='HeH')
    assert v['alpha'] < 3.e-9 and v['density'] < 3.e-9
    if key != 'H':
        assert v['static'] < 3.e-9 and v['static_dm'] < 3.e-9
    if key == 'HeH' and negative:
        for k in ['field', 'nuclear', 'both']:
            assert v[k] < 1.e-7
            assert v[k+'_curvature'] < 1.e-7
            assert v[k+'_dm'] < 3.e-7


@pytest.mark.parametrize('key', ['HeH', 'LiH', 'water'])
@pytest.mark.parametrize('atoms', [[], [1], [1, 0]])
def test_common(device, key, atoms):
    m = ref.molecule(key)
    kw = dict(atoms=atoms, density=True, frequency=[0., .154, .181], damping=.008)
    a, b = [sp.solve(m, gpu=g, conv_tol_grad=1.e-10, conv_tol=1.e-13).magnetic_response(**kw)
            for g in (False, True)]
    for attr in ('magnetizability', 'shielding', 'reverse_shielding',
                 'rkb_density', 'nuclear_density'):
        x, y = getattr(a, attr), getattr(b, attr)
        assert isinstance(y, device.ndarray)
        assert_allclose(x, y.get(), atol=2.e-8, rtol=2.e-8)
    assert_allclose(b.isotropic_ppm.get(), a.isotropic_ppm, atol=2.e-4, rtol=1.e-7)
    assert np.max(b.response.residual) < 1.e-9


def test_constrained_hydrogen(device):
    m = ref.molecule('H')
    a, b = [sp.solve(m, gpu=g, light_speed=12., conv_tol_grad=1.e-11)
            .magnetic_response(fixed_axis=True) for g in (False, True)]
    assert_allclose(b.isotropic.get(), a.isotropic, atol=1.e-9)
    assert_allclose(b.isotropic_ppm.get(), a.isotropic_ppm, atol=1.e-7)
