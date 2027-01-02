"""Cartesian and directional EFG response on the CPU and GPU."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_efg import MODELS, direction, mp2_efg, ri, system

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
@pytest.mark.parametrize('project', [True, False])
def test_device(model, label, frozen, project):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    kw = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    v = direction(mf.mol)
    modes = np.stack([v, 2*v, 0.*v]) if project else None
    for fn in (mp2_efg.kernel, mp2_efg.gradients):
        extra = dict(directions=modes) if fn is mp2_efg.gradients else {}
        rows, test = (fn(ref, **kw, **extra) for ref in (mf, mf.to_gpu()))
        for a, b in zip(rows, test, strict=True):
            assert b['backend'] == 'gpu'
            assert b['response_residual'] < 1.e-8
            for key in ('V', 'rho0', 'C_Q_MHz', 'dV', 'dV_el', 'drho0', 'dM_orbital',
                        'dM_basis', 'dM_probe', 'dprincipal', 'deta', 'dC_Q_MHz'):
                if a.get(key) is None:
                    assert b.get(key) is None
                else:
                    assert_allclose(a[key], b[key], atol=5.e-8, rtol=1.e-9)
