"""Indirect nuclear coupling parity across NumPy and CuPy."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_ssc import MODELS, mp2_ssc, ri, system

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_coupling_device(model, label, frozen):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    kw = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss, nquad=30)
    a, b = (mp2_ssc.kernel(ref, **kw) for ref in (mf, mf.to_gpu()))
    assert b['backend'] == 'gpu'
    assert b['residual'] < 1.e-9
    assert b['reciprocity_error'] < 1.e-9
    for key in ('scf', 'corr', None):
        ref, test = (a, b) if key is None else (a[key], b[key])
        for k in ('J', 'K', 'K_iso', 'J_iso'):
            for term, value in ref[k].items():
                assert np.isfinite(test[k][term]).all()
                assert_allclose(value, test[k][term], atol=2.e-8, rtol=1.e-9)
