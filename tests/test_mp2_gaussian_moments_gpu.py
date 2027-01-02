"""A100/CPU parity of Gaussian derivatives and all five coupling channels."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_gaussian_moments import MODELS, mp2_ssc, ri, system
from electrolites import mp2_efg

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'ss'])
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_device(model, label, frozen):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    kw = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    models = {0: 3., 1: 'charge'}
    refs = mf, mf.to_gpu()
    a, b = (mp2_ssc.kernel(ref, [(0, 1)], magnetization=models, **kw) for ref in refs)
    assert b['backend'] == 'gpu'
    for name in ('scf', 'corr'):
        for key, x in a[name]['K'].items():
            assert_allclose(x, b[name]['K'][key], atol=3.e-8, rtol=1.e-9)
    cpu, gpu = (mp2_efg.gradients(ref, [0, 1], probe=models, **kw) for ref in refs)
    for x, y in zip(cpu, gpu, strict=True):
        assert y['backend'] == 'gpu'
        for key in ('probe_exponent', 'V', 'rho0', 'dV', 'drho0', 'dM_orbital'):
            assert_allclose(x[key], y[key], atol=3.e-8, rtol=1.e-9)
