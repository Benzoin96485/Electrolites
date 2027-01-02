"""Device derivatives, analyzer strengths and native analytic harmonic modes."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import mp2_raman_orca, mp2_vcd as demo
from electrolites import mp2_hyper_raman as hr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('geom,core', [(demo.WATER, 0), (demo.WATER, 1),
                                       (mp2_raman_orca.CO, 2), (demo.PEROXIDE, 0)])
def test_response(geom, core, monkeypatch):
    mf = demo.reference(geom, '6-31g')
    cpu = hr.kernel(mf, frozen=core, laser_nm=1064.)
    gpu = mf.to_gpu()
    monkeypatch.setattr(gpu, 'to_cpu', lambda: pytest.fail('unexpected host SCF'))
    dev = hr.kernel(gpu, frozen=core, laser_nm=1064.)
    assert dev['backend'] == 'gpu'
    assert dev['gamma_asymmetry'] < 1.e-8
    for key in ('gamma', 'gamma_average', 'beta', 'dipole', 'derivative',
                'hessian', 'frequency', 'activity', 'depolarization', 'vv', 'hv', 'stokes'):
        assert_allclose(dev[key], cpu[key], atol=5.e-8, rtol=2.e-8, err_msg=key)
    assert_allclose(np.abs(dev['tensor']), np.abs(cpu['tensor']), atol=2.e-8)
    elec = hr.electric(gpu, frozen=core)
    assert elec['backend'] == 'gpu'
    assert_allclose(elec['gamma'], dev['gamma'], atol=2.e-9)
