"""Device checks for finite and mixed moment distributions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_gaussian_shielding import MODELS, POINT, mp2_shielding, ri, rot, system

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
@pytest.mark.parametrize('gauge', ['london', 'common'])
def test_device(model, label, frozen, gauge):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    refs = mf, mf.to_gpu()
    opts = dict(frozen=frozen, c_os=os, c_ss=ss, auxbasis=auxbasis)
    kw = dict(atoms=[1, 0], magnetization={0: 'charge', 1: 2.1})
    points = dict(points=[POINT, POINT+1., POINT-1.], magnetization={0: 1.1, 2: 2.2})
    origin = 'giao' if gauge == 'london' else 'site'
    for probes in (kw, points):
        a, b = (mp2_shielding.kernel(m, origin=origin, **opts, **probes) for m in refs)
        assert b['backend'] == 'gpu'
        for name in ('total', 'corr', 'scf_dia', 'corr_dia', 'corr_para'):
            assert_allclose(b[name], a[name], atol=4.e-8, rtol=1.e-9)
    a, b = (rot.spin_rotation(m, gauge=gauge, **opts, **kw) for m in refs)
    assert b['backend'] == 'gpu'
    assert np.array_equal(a['magnetization_exponents'], b['magnetization_exponents'])
    for name in ('total', 'electronic_corr', 'shielding', 'shielding_dia'):
        assert_allclose(a[name], b[name], atol=4.e-8, rtol=1.e-9)
