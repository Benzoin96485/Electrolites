"""Device parity of scaled MP2 density coefficients and plane profiles."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import mp2_ri_motion as ri
from benchmarks.mp2_density_motion_orca import FIELD
from benchmarks.mp2_scaled_motion_orca import MODELS
from benchmarks.spinor_hessian import molecule
from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as mr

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
    mf = ri.solve(m, method=method)
    v = ri.direction(m)
    kw = dict(frozen=1, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss,
              correlation_only=model in ('ss', 'sos'))
    z = np.linspace(-.1, 1.1, 9)

    def compute(x):
        d = md.nuclear(x, v, **kw)
        e = md.electric(x, z, order=3, **kw)
        a = mr.kernel(x, z, v, polarization=FIELD, order=2, bond=(0, 1), fractional=True, **kw)
        return d, (e.reference, e.first, e.second, e.third, a.first.derivative, a.second.derivative)

    (a, cpu), (b, gpu) = compute(mf), compute(mf.to_gpu())
    assert isinstance(b.density, cp.ndarray) and isinstance(b.derivative, cp.ndarray)
    assert_allclose(a.density, b.density.get(), atol=1.e-10, rtol=1.e-10)
    assert_allclose(a.derivative, b.derivative.get(), atol=1.e-10, rtol=1.e-10)
    for p, q in zip(cpu, gpu, strict=True):
        for name in ('charge', 'density', 'electrons', 'first_moment'):
            assert_allclose(getattr(p, name), getattr(q, name), atol=2.e-9, rtol=1.e-10)
