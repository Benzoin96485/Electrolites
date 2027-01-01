"""Device and independent finite-field spinor VCD checks."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_vcd as check
from electrolites import spinor_vcd
from test_spinor_vcd import molecule, solve

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('label', ['HeH', 'H4', 'water'])
def test_device(label):
    m = molecule(label)
    c = 12. if label != 'water' else 137.
    cpu, gpu = [solve(m, c, use) for use in (False, True)]
    before = gpu.rkb_density.copy()
    a, b = cpu.vcd(), gpu.vcd()
    cp.testing.assert_array_equal(before, gpu.rkb_density)
    assert b['backend'] == 'gpu' and b['projection_error'] < 1.e-10
    for key in ('apt', 'aat'):
        assert_allclose(a[key], b[key], atol=3.e-8, rtol=0.)
    for key in ('frequency', 'rotatory_strength', 'ir_intensity'):
        assert_allclose(a[key], b[key], atol=3.e-5, rtol=0.)
    ref = spinor_vcd.tensors(cpu, gauge='common', balance='rkb')
    alt = gpu.vcd(cp.asarray(cpu.hessian()), gauge='common', balance='rkb')
    assert_allclose(ref['aat'], alt['aat'], atol=3.e-8, rtol=0.)


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('balance', ['rkb', 'rmb'])
def test_mixed_phase(gauge, balance):
    out = check.check(gauge=gauge, balance=balance, gpu=True)
    assert out['backend'] == 'gpu'
    assert out['error'] < 1.e-8
