"""London MP2 wavefunction response on an A100 or equivalent device."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import mp2_vcd as demo
from benchmarks import mp2_vcd_london as loops
from electrolites import mp2_vcd as mv

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('frozen,basis', [(0, 'sto-3g'), (2, '6-31g'), (2, 'cc-pvdz')])
def test_london_device(frozen, basis, monkeypatch):
    cpu = demo.reference(basis=basis)
    gpu = cpu.to_gpu()
    point = np.array([1.2, -1.5, .8])
    before = gpu.mo_coeff.copy()

    def forbid(*args, **kwargs):
        pytest.fail('unexpected host conversion')

    monkeypatch.setattr(type(gpu), 'to_cpu', forbid)
    a = mv.kernel(cpu, gauge='london', frozen=frozen, origin=point)
    b = mv.kernel(gpu, gauge='london', frozen=frozen, origin=point)
    assert b['backend'] == 'gpu'
    cp.testing.assert_array_equal(before, gpu.mo_coeff)
    for key in ('hessian', 'apt', 'apt_expectation', 'aat', 'dipole_expectation', 'apt_velocity'):
        assert_allclose(a[key], b[key], rtol=0, atol=2.e-9)
    for key in ('frequency', 'ir_intensity', 'rotatory_strength'):
        assert_allclose(a['expectation'][key], b['expectation'][key], atol=2.e-6, rtol=2.e-8)


def test_device_scf():
    mol = gto.M(atom=demo.PEROXIDE, basis='6-31g', unit='Bohr', verbose=0)
    # Do not gate on differences of ~150 Eh energies down to 1e-13.
    # Check the orbital stationarity directly as well as SCF convergence.
    mf = scf.RHF(mol).to_gpu().run(conv_tol=2.e-11, conv_tol_grad=1.e-9)
    assert mf.converged
    point = np.array([1.2, -1.5, .8])
    a = mv.tensors(mf, frozen=2, gauge='london')
    b = mv.tensors(mf, frozen=2, gauge='london', origin=point)
    assert a['canonical_residual'] < 1.e-8
    assert_allclose(b['aat']-a['aat'], -.25*np.cross(point, a['apt_expectation']), atol=1.e-8)


def test_complex_determinants():
    info = loops.check(demo.reference(), [1.2, -1.5, .8], 2, .0016, gpu=True)
    assert info['aat'] < 8.e-8 and info['apt'] < 5.e-9
