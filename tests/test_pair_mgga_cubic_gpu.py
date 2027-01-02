"""One-orbital real electric fields on the GPU."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import pair_mgga_cubic as bench
from electrolites import multipole, scf_raman

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name', ['na', 'j', 'jk'])
def test_pair(name):
    cpu = bench.pair.solve(name)
    mf = bench.pair.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    ni = mf._numint
    c, e = mf.mo_coeff.copy(), mf.mo_energy.copy()
    expected = scf_raman.raman_response(cpu)
    actual = scf_raman.raman_response(mf)
    for key in ('polarizability', 'hyperpolarizability', 'derivative'):
        assert_allclose(actual[key], expected[key], atol=2.e-6, rtol=2.e-7)
    if name == 'j':
        mp = multipole.polarizability(mf, velocity=False)
        beta = multipole.hyperpolarizability(mf)
        assert_allclose(mp['dipole_dipole'], actual['polarizability'], atol=1.e-7, rtol=0.)
        assert_allclose(beta, actual['hyperpolarizability'], atol=1.e-7, rtol=0.)
    assert mf._numint is ni
    cp.testing.assert_array_equal(mf.mo_coeff, c)
    cp.testing.assert_array_equal(mf.mo_energy, e)


def test_uks_boundary():
    obj = bench.unrestricted('pair', gpu=True)
    with pytest.raises(NotImplementedError, match='tau_W'):
        multipole.hyperpolarizability(obj)
