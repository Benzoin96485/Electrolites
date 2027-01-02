"""Shielding and NICS parity on the CPU and GPU."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_shielding import MODELS, POINT, mp2_shielding, ri, system

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('origin', ['giao', 'site', 'charge'])
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_shielding_device(model, origin, label, frozen):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    gpu = mf.to_gpu()
    kw = dict(origin=origin, frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    points = [mf.mol.atom_coord(0), POINT]
    a, b = (mp2_shielding.kernel(ref, points=points, **kw) for ref in (mf, gpu))
    assert b['backend'] == 'gpu'
    assert b['residual'] < 1.e-9
    for k in ('scf', 'corr', 'total', 'isotropic', 'dia', 'para', 'scf_dia', 'corr_para'):
        assert_allclose(a[k], b[k], atol=3.e-8, rtol=1.e-9)
    if label == 'peroxide':
        a, b = (mp2_shielding.nics(ref, range(4), **kw) for ref in (mf, gpu))
        for k in ('tensor', 'iso', 'zz', 'in_plane'):
            assert_allclose(a[k], b[k], atol=3.e-8, rtol=1.e-9)
