"""A100 parity of molecular Raman tensors, hyper-Raman tensors and spectra."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_ri_motion import molecule, solve
from benchmarks.mp2_ri_raman_orca import MODELS
from electrolites import mp2_hyper_raman as hr
from electrolites import mp2_raman as raman

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model', MODELS)
def test_device(model):
    method, auxbasis, c_os, c_ss = MODELS[model]
    m = molecule('water')
    mf = solve(m, method=method)
    opts = dict(frozen=1, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss,
                laser_nm=532., mass=[16., 1., 2.])
    hess = None if auxbasis is None else np.diag(np.linspace(.15, .5, 3*m.natm))
    for mod in (raman, hr):
        a, b = (mod.kernel(x, hessian=hess, **opts) for x in (mf, mf.to_gpu()))
        assert b['backend'] == 'gpu'
        for key in ('dipole', 'e_corr', 'alpha', 'beta', 'derivative', 'frequency', 'activity',
                    'stokes', 'gamma', 'hessian'):
            if key in a:
                assert_allclose(a[key], b[key], rtol=5.e-9, atol=3.e-8)
