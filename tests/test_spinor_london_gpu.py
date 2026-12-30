"""Device evaluation of the field-dependent determinant pair."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_london as ref
from electrolites import spinor_doublet as sd, x2c_spinor as sp
from electrolites import _spinor_magnetic as mag


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('gauge,balance', [('common', 'rmb'), ('london', 'rkb'), ('london', 'rmb')])
def test_complex_reference(device, gauge, balance):
    row = ref.check('p', gauge=gauge, balance=balance, gpu=True)
    assert row['energy'] < 2.e-12
    assert row['maximum'] < 1.e-11


def test_additional_unpaired(device):
    cpu, gpu = [sp.solve(ref.trimer(), light_speed=12., gpu=g) for g in (False, True)]
    # Two additional small singular values exercise the complementary
    # products on the device. The comparison includes a rank deficiency.
    rng = np.random.default_rng(23)
    v = rng.normal(size=(12, 12))+1j*rng.normal(size=(12, 12))
    a = (cpu._system.ao@np.linalg.qr(v)[0])[:, :6]
    b = a[:, 3:]
    h = rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3))
    s = np.asarray([.08, 0.])
    expected = mag._cross(cpu._system, a[:, :3], b, s, h, -1.6)
    actual = mag._cross(gpu._system, device.asarray(a[:, :3]), device.asarray(b), s,
                        device.asarray(h), -1.6)
    for x, y in zip(expected, actual, strict=True):
        assert_allclose(x, y.get(), rtol=2.e-12, atol=2.e-12)


def test_spherical_and_cartesian_basis(device):
    for cart in (False, True):
        m = ref.trimer(True)
        m.cart = cart
        a, b = [sd.project(sp.solve(m, gpu=gpu, light_speed=12., conv_tol_grad=2.e-11),
                           gauge='london', balance='rmb') for gpu in (False, True)]
        assert isinstance(b.densities, device.ndarray)
        assert_allclose(a.G, b.G, rtol=0., atol=2.e-8)
        for x, y in zip(a.hyperfine, b.hyperfine, strict=True):
            assert_allclose(a.g@x.reduced, b.g@y.reduced, rtol=0., atol=2.e-8)
