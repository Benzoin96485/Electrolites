"""A two-electron virtual-block rebuild also uses the device Fock and grid."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import two_electron_tpss as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name', ['na', 'h3', 'j', 'jk'])
def test_response_on_device(name):
    cpu = bench.solve(name)
    gpu = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    c, e = gpu.mo_coeff.copy(), gpu.mo_energy.copy()
    ref = vib.ir(cpu)
    native = vib.ir(gpu)
    adjoint = vib.ir_tensors(gpu)
    cp.testing.assert_array_equal(gpu.mo_coeff, c)
    cp.testing.assert_array_equal(gpu.mo_energy, e)
    for result in (native, adjoint):
        assert result['backend'] == 'gpu'
        assert_allclose(result['apt'], ref['apt'], atol=1.e-6, rtol=0.)
    assert_allclose(native['hessian'], ref['hessian'], atol=1.e-6, rtol=0.)
    assert_allclose(native['ir_intensity'], ref['ir_intensity'], atol=.001, rtol=1.e-5)
