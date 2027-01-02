"""Use identical orbitals and native device orbitals for analytic MP2 tensors."""
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import mp2_vcd as demo
from electrolites import mp2_vcd as mv

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('frozen,basis', [(0, 'sto-3g'), (2, 'sto-3g'), (2, 'cc-pvdz')])
def test_full_device(frozen, basis, monkeypatch):
    cpu = demo.reference(basis=basis)
    gpu = cpu.to_gpu()
    point = [1., -1.5, .4]
    expected = mv.kernel(cpu, frozen=frozen, origin=point)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected conversion of the SCF reference')

    monkeypatch.setattr(type(gpu), 'to_cpu', forbid)
    ref = gpu.mo_coeff.copy()
    actual = mv.kernel(gpu, frozen=frozen, origin=point)
    cp.testing.assert_array_equal(ref, gpu.mo_coeff)
    assert actual['backend'] == 'gpu'
    for key in ('gradient', 'hessian', 'apt', 'aat', 'apt_velocity', 'dipole', 'e_corr'):
        assert_allclose(actual[key], expected[key], atol=2.e-9, rtol=0.)
    for gauge in ('length', 'velocity'):
        for key in ('frequency', 'ir_intensity', 'rotatory_strength'):
            assert_allclose(actual[gauge][key], expected[gauge][key], atol=2.e-6, rtol=2.e-8)


def test_native():
    mol = gto.M(atom=demo.PEROXIDE, unit='Bohr', basis='6-31g', verbose=0)
    # Do not gate on differences of ~150 Eh energies down to 1e-13.
    # Check the orbital stationarity directly as well as SCF convergence.
    mf = scf.RHF(mol).to_gpu().run(conv_tol=2.e-11, conv_tol_grad=1.e-9)
    assert mf.converged and isinstance(mf.mo_coeff, cp.ndarray)
    ref = demo.solve(mol)
    a, b = [mv.tensors(f, frozen=2) for f in (mf, ref)]
    assert a['canonical_residual'] < 1.e-8
    for key in ('gradient', 'apt', 'aat', 'apt_velocity', 'dipole', 'e_corr'):
        assert_allclose(a[key], b[key], atol=3.e-7, rtol=0.)
    assert a['response_residual'] < 1.e-8


def test_vcd_control():
    row = demo.check(demo.reference(), 2, [-2., 0., 1.], True, .002)
    assert row['error'] < 1.e-7
