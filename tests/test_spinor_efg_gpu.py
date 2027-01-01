"""CPU and CUDA response in the raw RKB and electronic representations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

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


@pytest.mark.parametrize('label', ['cart', 'water', 'LiH', 'H2+'])
def test_efg_geometry(label, device):
    m = molecule(label)
    a, b = np.random.default_rng(123).normal(size=(2, m.natm, 3))
    v = np.stack((a, b, a-b))
    kw = dict(light_speed=12., field=(.003, -.002, .001), conv_tol_grad=1.e-11)
    ref = sp.solve(m, **kw)
    g = sp.solve(m, gpu=True, dm0=ref.density, **kw)
    x = ref.efg_grad()
    y = g.efg_grad(directions=device.asarray(v))
    assert isinstance(g.nuclear_response(directions=v).fock, device.ndarray)
    for row, r in zip(x, y, strict=True):
        assert r['backend'] == 'gpu'
        for k in ['V', 'rho0', 'V_el', 'principal']:
            assert_allclose(row[k], r[k], atol=1.e-8, rtol=1.e-10)
        for k in ['dV', 'drho0', 'dM_basis', 'dM_probe', 'dM_orbital', 'dC_Q_MHz', 'deta']:
            if row[k] is None:
                assert r[k] is None
            else:
                assert_allclose(np.einsum('pac,ac...->p...', v, row[k]), r[k],
                                atol=2.e-8, rtol=1.e-9)
