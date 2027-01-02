"""Analytic MP2 third derivatives and independent GPU references."""
import json

from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import mp2_raman_orca as native, mp2_vcd as demo
from electrolites import mp2_raman as rr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['water', 'water_fc', 'h2co', 'peroxide'])
def test_device(name, monkeypatch):
    xyz, basis, frozen = native.CASES[name]
    m = demo.reference(xyz, basis)
    gpu = m.to_gpu()
    source = gpu.mo_coeff.copy()

    def deny(*args, **kwargs):
        pytest.fail('unexpected conversion of the wavefunction')

    monkeypatch.setattr(type(gpu), 'to_cpu', deny)
    a, b = [rr.kernel(x, frozen=frozen, laser_nm=514.) for x in (m, gpu)]
    cp.testing.assert_array_equal(source, gpu.mo_coeff)
    assert b['backend'] == 'gpu'
    for key in ('alpha', 'beta', 'dipole', 'derivative', 'hessian', 'e_corr'):
        assert_allclose(a[key], b[key], atol=1.e-8, rtol=0.)
    for key in ('frequency', 'depolarization', 'activity', 'stokes'):
        assert_allclose(a[key], b[key], atol=1.e-6, rtol=1.e-8)
    assert b['beta_asymmetry'] < 1.e-8
    other = rr.electric(gpu, frozen=frozen)
    assert_allclose(other['beta'], a['beta'], atol=1.e-8, rtol=0.)


def test_native_device():
    mol = gto.M(atom=demo.WATER, unit='Bohr', basis='cc-pvdz', verbose=0)
    m = scf.RHF(mol).to_gpu().run(conv_tol=2.e-11, conv_tol_grad=1.e-9)
    assert m.converged
    a = rr.tensors(m)
    assert a['canonical_residual'] < 1.e-8
    data = json.loads(native.DATA.read_text())
    assert_allclose(data['water']['alpha'], a['alpha'], atol=2.e-7, rtol=0.)
    assert_allclose(native.cartesian(data['num-water-2']), a['derivative'], atol=1.e-5, rtol=0.)
