"""Device checks for the electric and magnetic picture-change response."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import electric_pc_grad as demo
from electrolites import efg_hfc as eh
from test_electric_pc_grad import AXIS, closed
from test_magnetic_pc_grad import reference

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def check(cpu, gpu, *, directions=AXIS):
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    x = eh.gradients(cpu, directions=directions)
    y = eh.gradients(gpu, directions=directions)
    for a, b in zip(x, y, strict=True):
        assert b['backend'] == 'gpu' and a['backend'] == 'cpu'
        assert a['grid_response'] == b['grid_response']
        assert b['response_residual'] < 2.e-9
        assert a.keys() == b.keys()
        for key in ('dV', 'dV_el', 'dV_nuc', 'drho0'):
            assert_allclose(b[key], a[key], atol=2.e-8, rtol=0)
        if 'dA' in a:
            assert_allclose(b['dA']/b['prefactor'], a['dA']/a['prefactor'], atol=2.e-8, rtol=0)


@pytest.mark.parametrize('method, ks, df, atomic', [
    ('nr', False, False, False), ('dkh1', False, True, False), ('x2c', False, False, True),
    ('dkh2', True, False, False), ('x2c', True, True, False)])
def test_restricted(method, ks, df, atomic):
    mf = closed(method, ks=ks, one_centre=atomic, df=df)
    gpu = mf.to_gpu()
    check(mf, gpu, directions=None)
    if df:
        check(gpu.to_cpu(), gpu)


@pytest.mark.parametrize('method', ['dkh2', 'x2c'])
def test_one_electron(method):
    mf = reference(method)
    check(mf, mf.to_gpu(), directions=np.stack([AXIS, -.175*AXIS, np.zeros_like(AXIS)]))


@pytest.mark.parametrize('method, xc, df', [('dkh2', 'HF', False), ('x2c', 'PBE0', True)])
def test_radical(method, xc, df):
    opts = dict(speed=17., finite=True, df=df)
    cpu = demo.spin.nh2(method, xc, 0., **opts)
    gpu = demo.spin.nh2(method, xc, 0., device=True, **opts)
    assert_allclose(cpu.e_tot, gpu.e_tot, rtol=0, atol=2.e-9)
    check(cpu, gpu)


def test_gaussian_mossbauer():
    mf = demo.iron('dkh22_gauss')
    opts = dict(spin=demo.FE_SPIN, geometry='model', calibration=demo.standard(mf))
    cpu = demo.spectrum(mf, opts, gradient=True)
    gpu = demo.spectrum(mf.to_gpu(), opts, gradient=True)
    for key in cpu:
        assert_allclose(gpu[key], cpu[key], atol=3.e-7, rtol=1.e-7)
