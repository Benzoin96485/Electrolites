"""Nuclear field response and conversion on the CUDA backend."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_ssc as ref


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water'])
@pytest.mark.parametrize('negative', [False, True])
def test_spherical(device, label, negative):
    v = ref.check(label, gpu=True, negative=negative, exponent=4.7)
    assert v['rpa'] < 2.e-11
    assert v['density'] < 3.e-10
    assert v['reciprocity'] < 2.e-14
    if negative:
        assert v['finite'] < 1.e-8


@pytest.mark.parametrize('label', ['H2', 'LiH', 'water'])
def test_couplings(device, label):
    cpu, gpu = [ref._state(label, g, None).spin_spin(masses={'H': 2}, density=True)
                for g in (False, True)]
    for key in ['energy_derivative', 'K', 'J', 'K_iso', 'J_iso']:
        x = getattr(gpu, key)
        assert isinstance(x, device.ndarray)
        assert_allclose(x.get(), getattr(cpu, key), atol=1.e-5, rtol=3.e-7)
    assert isinstance(gpu.magnetic.nuclear_density, device.ndarray)
    assert_allclose(gpu.energy_derivative.get(), cpu.energy_derivative, atol=1.e-15)
    a, b = (v.with_isotopes({'H': 1}).couplings() for v in (cpu, gpu))
    assert_allclose(list(a.values()), list(b.values()), atol=2.e-5, rtol=3.e-7)


def test_limit(device):
    q = ref.limit('H2', gpu=True)
    err = np.asarray(q['error'])
    assert np.all(err[1:] < .28*err[:-1])
