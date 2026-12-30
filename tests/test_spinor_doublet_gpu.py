"""Kramers pairs, physical tensors and full spinor maps on A100."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_doublet as ref
from electrolites import spinor_doublet as sd, x2c_spinor as sp


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('heavy', [False, True])
def test_signed_pair_matrices(device, heavy):
    d = ref.determinants(heavy=heavy, gpu=True)
    assert max(d['h']+[d['zeeman']]) < 1.e-12


@pytest.mark.parametrize('z', [1, 54])
def test_ions(device, z):
    r = ref.hydrogenic(z, gpu=True)
    assert r['e_error'] < 2.e-8 and r['g_error'] < 2.e-10 and r['h_rel'] < 1.e-7


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('balance', ['rkb', 'rmb'])
def test_origin_and_frame(device, gauge, balance):
    m = ref.molecule('one')
    a, b = [sd.one_electron(m, balance=balance, gauge=gauge, light_speed=12., gpu=gpu)
            for gpu in (False, True)]
    assert isinstance(b.densities, device.ndarray)
    assert_allclose(a.g, b.g, atol=1.e-11, rtol=0.)
    assert_allclose(a.spin, b.spin, atol=1.e-11, rtol=0.)
    for x, y in zip(a.hyperfine, b.hyperfine, strict=True):
        assert_allclose(x.A, y.A, rtol=0., atol=1.e-8)


def test_response(device):
    m = ref.trimer()
    state = sp.solve(m, gpu=True, light_speed=12.)
    a = sd.project(state)
    assert isinstance(a.densities, device.ndarray)
    assert_allclose(a.operator(sd._metric(state._system)), 3.*np.eye(2), atol=1.e-13)
    b = sd.project(sp.solve(m, light_speed=12.))
    assert_allclose(a.g, b.g, atol=5.e-9, rtol=0.)
    assert_allclose(a.magnetic_response(4.).susceptibility_cm3_mol,
                    b.magnetic_response(4.).susceptibility_cm3_mol, atol=1.e-9)
