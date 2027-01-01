"""Device-resident Sternheim tensors with independent real-space controls."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_sternheim as ref
from electrolites import spinor_ssc as ssc


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2'])
@pytest.mark.parametrize('width', ['point', 2.3])
def test_tensors(device, label, width):
    a, b = [ssc.sternheim(ref._state(label, gpu, 12.), magnetization=width)
            for gpu in (False, True)]
    assert a.pairs == b.pairs
    for key in ('J', 'K', 'J_diamagnetic', 'energy_derivative'):
        got = getattr(b, key)
        assert isinstance(got, device.ndarray)
        assert_allclose(got.get(), getattr(a, key), atol=2.e-14 if key == 'energy_derivative'
                        else 3.e-6, rtol=1.e-9)
    raw = ref.grid(ref._state(label, True, 12.), b.pairs, magnetization=width, level=6)
    assert_allclose(b.diamagnetic.large.get()*12.**4, raw[0], atol=9.e-7, rtol=0.)
    assert_allclose(b.diamagnetic.small.get()*12.**4, raw[1], atol=8.e-8, rtol=0.)


@pytest.mark.parametrize('label', ['H2', 'water'])
def test_large_c_limit(device, label):
    e = np.asarray(ref.limit(label, gpu=True)['errors'])
    assert np.all(e[1:] < .28*e[:-1])
    assert e[-1, 1] < 3.e-4 and e[-1, 0] < .03
