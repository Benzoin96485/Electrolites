"""CUDA tests for field-dependent pair curvature."""
from dataclasses import fields

import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_magnetic_balance as ref
from electrolites import spinor_magnetism as sm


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
@pytest.mark.parametrize('key', ['H', 'H2+', 'H3', 'HeH', 'LiH'])
@pytest.mark.parametrize('pair', [0, 1])
def test_components(device, key, gauge, balance, pair):
    m = ref.molecule(key)
    kw = dict(gauge=gauge, balance=balance, pair=pair, light_speed=12.,
              magnetization=4.7 if pair else 'charge')
    x, y = [sm.one_electron(m, gpu=g, **kw) for g in (False, True)]
    assert_allclose(x.energy, y.energy, atol=3.e-11, rtol=0.)
    for a, b in zip((x, x.direct, x.negative, x.electronic),
                    (y, y.direct, y.negative, y.electronic), strict=True):
        for f in fields(sm.Tensors):
            t = getattr(b, f.name)
            assert isinstance(t, device.ndarray)
            assert_allclose(getattr(a, f.name), t.get(), atol=3.e-10, rtol=2.e-10)


@pytest.mark.parametrize('key', ['H2+', 'HeH', 'LiH'])
def test_limit(device, key):
    r = ref.extrapolate(key, gpu=True)
    assert r['chi'][-1] < 1.e-10
    assert r['sigma'][-1] < 1.e-10
