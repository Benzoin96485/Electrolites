"""A100 parity of explicit and orbital contributions to MP2 force constants."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_ri_motion import molecule, solve
from benchmarks.mp2_ri_raman_orca import MODELS
from electrolites import mp2_hessian, mp2_hyper_raman, mp2_raman

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('label,core', [('water', 1), ('cart', 0)])
def test_device(model, label, core):
    method, auxbasis, os, ss = MODELS[model]
    m = molecule(label)
    mf = solve(m, method=method)
    opts = dict(frozen=core, auxbasis=auxbasis, c_os=os, c_ss=ss)
    device = mf.to_gpu()
    a, b = [mp2_hessian.kernel(x, **opts) for x in (mf, device)]
    assert b['backend'] == 'gpu'
    for key in ('e_corr', 'gradient', 'hessian'):
        assert_allclose(a[key], b[key], atol=1.e-9, rtol=1.e-10)
    assert_allclose(a['gradient'], mp2_hessian.gradient(device, **opts), atol=1.e-9)
    assert b['hessian_asymmetry'] < 1.e-9
    if label == 'water' and model == 'scs':
        for mod in (mp2_raman, mp2_hyper_raman):
            s = mod.kernel(device, **opts)
            t = mod.kernel(mf, hessian=a['hessian'], **opts)
            assert_allclose(s['hessian'], a['hessian'], atol=1.e-9)
            assert_allclose(s['frequency'], t['frequency'], atol=1.e-6)
            assert_allclose(s['activity'], t['activity'], atol=1.e-7)
            assert np.isfinite(s['frequency']).all()
