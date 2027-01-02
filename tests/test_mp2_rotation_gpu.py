"""Compare rotational tensors, including spin components, across host and A100."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_magnetizability import MODELS, ri, system
from electrolites import mp2_rotation as rot

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_rotation_device(gauge, model, label, frozen):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    gpu = mf.to_gpu()
    kw = dict(gauge=gauge, frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    for fn in (rot.spin_rotation, rot.rotational_g):
        a, b = (fn(ref, **kw) for ref in (mf, gpu))
        assert b['backend'] == 'gpu'
        keys = ('total', 'electronic', 'electronic_corr', 'electronic_scf', 'nuclear')
        extra = ('shielding', 'shielding_dia') if fn is rot.spin_rotation else ('magnetizability',)
        for k in keys+extra:
            assert np.isfinite(b[k]).all()
            assert_allclose(a[k], b[k], atol=2.e-8, rtol=1.e-9)
        assert b['magnetic_residual'] < 1.e-9
