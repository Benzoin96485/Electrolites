"""Compare both RI-MP2 magnetic gauges on the host and device."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.mp2_ri_vcd import GAUGES, MASS, POINT, ri, system
from electrolites import mp2_vcd

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('method', ri.METHODS)
@pytest.mark.parametrize('gauge', GAUGES)
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_ri_vcd(method, gauge, label, frozen):
    mf = ri.solve(system(label), method=method)
    kw = dict(auxbasis=ri.PAIR, gauge=gauge, frozen=frozen, origin=POINT,
              mass=MASS if label == 'peroxide' else None)
    a, b = [mp2_vcd.kernel(x, **kw) for x in (mf, mf.to_gpu())]
    assert b['backend'] == 'gpu'
    for key in ('dipole', 'dipole_expectation', 'e_corr', 'norm_squared', 'apt',
                'apt_expectation', 'apt_velocity', 'aat', 'gradient', 'hessian'):
        assert_allclose(a[key], b[key], atol=2.e-9, rtol=1.e-10)
    for kind in ('length', 'velocity', 'expectation'):
        for key in ('frequency', 'ir_intensity', 'rotatory_strength'):
            assert_allclose(a[kind][key], b[kind][key], atol=4.e-7, rtol=1.e-8)
