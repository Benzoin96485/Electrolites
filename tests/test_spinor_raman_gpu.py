"""Analytic electric response gradients on CUDA."""
import pytest
from numpy.testing import assert_allclose
from benchmarks import spinor_raman as bench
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


@pytest.mark.parametrize('label', ['HeH', 'cart', 'LiH', 'water'])
def test_gradients(device, label):
    m = bench.system(label)
    kw = dict(light_speed=12., field=(.002, -.001, .003), conv_tol_grad=1.e-11)
    a = sp.solve(m, **kw)
    b = sp.solve(m, dm0=a.density, gpu=True, **kw)
    for w, g in ((0., 0.), (.074, .006)):
        x = a.raman(w, damping=g, translation=False)
        y = b.raman(w, damping=g, translation=False)
        assert y.residual < 1.e-8
        for key in ('dipole_terms', 'polarizability_terms'):
            for term in ('operators', 'interaction', 'metric', 'total'):
                assert_allclose(getattr(getattr(x, key), term),
                                getattr(getattr(y, key), term), atol=1.e-7, rtol=1.e-8)
