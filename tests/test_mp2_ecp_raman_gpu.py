"""Host versus device derivatives of valence MP2 electric tensors."""
from numpy.testing import assert_allclose
import pytest

from benchmarks.mp2_ri_vcd import ri
from electrolites import mp2_hessian, mp2_hyper_raman, mp2_ir, mp2_raman
from test_mp2_ecp_magnetizability import cluster
from test_mp2_ecp_raman import MODELS

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS)
def test_response(method, aux, frozen, os, ss, monkeypatch):
    mf = ri.solve(cluster(), method=method)
    dev = mf.to_gpu()
    monkeypatch.setattr(dev, 'to_cpu', lambda: pytest.fail('CPU reference conversion'))
    opts = dict(auxbasis=aux, frozen=frozen, c_os=os, c_ss=ss)
    for module, keys in [(mp2_hessian, ['gradient']),
                         (mp2_ir, ['apt', 'gradient', 'ir_intensity']),
                         (mp2_raman, ['alpha', 'beta', 'derivative', 'activity']),
                         (mp2_hyper_raman, ['gamma', 'derivative', 'activity'])]:
        a, b = (module.kernel(x, **opts) for x in (mf, dev))
        assert b['backend'] == 'gpu'
        assert max(b['hessian_asymmetry'], b['response_residual']) < 1.e-9
        for key in keys+['hessian', 'e_corr']:
            assert_allclose(a[key], b[key], rtol=1.e-8, atol=1.e-8)
