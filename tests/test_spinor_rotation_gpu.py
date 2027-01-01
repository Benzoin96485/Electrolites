"""A100 and other CUDA devices, including independent velocity perturbations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_rotation as ref


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')
    return cp


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'H2'])
def test_external(device, label):
    v = ref.check(label, gpu=True, exponent=4.7)
    assert max(v['orbital'], v['spin']) < 5.e-9 and v['density'] < 2.e-9
    assert v['velocity'] < 5.e-7 and v['slopes'] < 2.e-7
    assert v['reciprocity'] < 1.e-10
    for key in ('nuc', 'orbital', 'spin'):
        assert v['g_'+key] < 2.e-9 and v['C_'+key] < 1.e-5


@pytest.mark.parametrize('negative', [True, False])
@pytest.mark.parametrize('label', ['LiH', 'water', 'H2'])
def test_device(device, label, negative):
    a, b = [ref._state(label, gpu, None).rotation(negative=negative, density=True)
            for gpu in (False, True)]
    for name, tol in [('spin_rotation', 1.e-6), ('rotational_g', 1.e-9)]:
        for attr in ('nuclear', 'positive_orbital', 'positive_spin', 'negative_orbital',
                     'negative_spin', 'electronic', 'total', 'isotropic'):
            v, w = (getattr(getattr(x, name), attr) for x in (a, b))
            assert isinstance(w, device.ndarray)
            assert_allclose(w.get(), v, rtol=0., atol=tol)
            if not negative and attr.startswith('negative_'):
                assert not np.count_nonzero(v)
    assert isinstance(b.rkb_density, device.ndarray)
    assert_allclose(b.rkb_density.get(), a.rkb_density, rtol=0., atol=1.e-9)


def test_omit_nuclei(device):
    x = ref._state('H2', True, None).rotation(atoms=())
    assert x.spin_rotation.total.shape == (0, 3, 3)
    assert x.spin_rotation.isotropic.shape == (0,)
    assert isinstance(x.rotational_g.total, device.ndarray)
    assert x.rkb_density is None
