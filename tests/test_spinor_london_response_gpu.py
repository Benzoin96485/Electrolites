"""Device tensors and explicit finite-field validation of the moving basis."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_london_finite as finite
from benchmarks import spinor_london_response as ref
from electrolites import spinor_london_response as sl


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('balance', ['rmb', 'rkb'])
def test_independent_primitive(device, gauge, balance):
    x = finite.check('HHeH', gpu=True, gauge=gauge, balance=balance, exponent=0.,
                     anchor=(.3, -.8, .9))
    e, s, d = x['errors']
    assert e < 2.e-7 and s < 2.e-9 and d < 5.e-8
    r = ref._state('HeH', True, 12.)
    assert max(ref.fock(r, gauge, balance)) < 1.e-11
    v = sl.shielding(r, gauge=gauge, balance=balance)
    assert_allclose(v.get(), r.london_response(gauge=gauge, balance=balance).ppm.get(),
                    atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('label', ['H2', 'LiH', 'water'])
@pytest.mark.parametrize('gauge,balance', [('common', 'rmb'), ('london', 'rmb'), ('london', 'rkb')])
def test_occupied(device, label, gauge, balance):
    a, b = [ref._state(label, dev, 12.).london_response(
        gauge=gauge, balance=balance, magnetization=4.7, density=True) for dev in (False, True)]
    for attr in ('magnetizability', 'shielding', 'reverse_shielding', 'rkb_density',
                 'nuclear_density'):
        x = getattr(b, attr)
        assert isinstance(x, device.ndarray)
        assert_allclose(x.get(), getattr(a, attr), atol=2.e-10, rtol=1.e-8)
    for attr in ('normalization', 'direct', 'relaxation'):
        a1, b1 = getattr(a, attr), getattr(b, attr)
        assert_allclose(b1.magnetizability.get(), a1.magnetizability, atol=2.e-10, rtol=1.e-8)
        assert_allclose(b1.shielding.get(), a1.shielding, atol=2.e-10, rtol=1.e-8)


def test_empty(device):
    a = ref._state('HeH', True, 12.).london_response(atoms=(), density=True)
    assert a.ppm.shape == (0, 3, 3)
    assert a.nuclear_density.shape[:2] == (0, 3)
    assert isinstance(a.magnetizability, device.ndarray)
