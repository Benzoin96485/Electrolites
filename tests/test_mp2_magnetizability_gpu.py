"""Host versus device magnetic energy curvatures."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_magnetizability import MODELS, POINT, mag, ri, system

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_device(gauge, model, label, frozen, monkeypatch):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    x = mf.to_gpu()

    def forbidden():
        pytest.fail('unexpected host conversion of SCF reference')

    monkeypatch.setattr(x, 'to_cpu', forbidden)
    kw = dict(frozen=frozen, origin=POINT, auxbasis=auxbasis, c_os=os, c_ss=ss, gauge=gauge)
    a, b = [mag.kernel(y, **kw) for y in (mf, x)]
    assert b['backend'] == 'gpu'
    for key in ('total', 'scf', 'corr', 'diamagnetic', 'paramagnetic', 'principal',
                'response', 'explicit', 'e_corr'):
        assert_allclose(a[key], b[key], atol=2.e-10, rtol=1.e-10)
    assert np.isfinite(b['total']).all()
    assert max(b['response_residual'], b['asymmetry']) < 1.e-10
