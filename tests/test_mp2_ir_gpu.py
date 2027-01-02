"""A100 comparison of atomic polar tensors and signed IR contributions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_ir import MODELS, molecule, solve
from electrolites import mp2_ir

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('label,frozen', [('water', 1), ('cart', 0)])
def test_device(model, label, frozen):
    method, auxbasis, os, ss = MODELS[model]
    m = molecule(label)
    mf = solve(m, method=method)
    opts = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    a, b = [mp2_ir.kernel(x, **opts) for x in (mf, mf.to_gpu())]
    assert b['backend'] == 'gpu'
    for key in ('dipole', 'apt', 'apt_hf', 'apt_corr', 'apt_charge', 'gradient', 'hessian'):
        assert_allclose(a[key], b[key], atol=1.e-9, rtol=1.e-10)
    for key in ('frequency', 'dipole_strength', 'ir_intensity', 'ir_intensity_by_atom',
                'ir_intensity_pair'):
        assert_allclose(a[key], b[key], atol=2.e-7, rtol=1.e-8)
    assert max(b['rotation_error'], b['translation_error']) < 1.e-9
    assert np.isfinite(b['ir_intensity']).all()
