"""Static GPU activities with unsmeared point-solute integrals."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import raman_point as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['rhf', 'uhf', 'pbe0', 'cam', 'tpssh'])
def test_point_modes(name):
    cpu = bench.solve(name)
    gpu = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    pcm = gpu.with_solvent
    charge = pcm._intermediates['q'].copy()
    epoch = gpu._point_epoch
    a, b = [vib.raman(mf, extrapolate=False) for mf in (cpu, gpu)]
    assert b['backend'] == 'gpu'
    assert_allclose(a['frequency'], b['frequency'], atol=.02, rtol=1.e-6)
    assert_allclose(a['derivative'], b['derivative'], atol=2.e-5, rtol=1.e-6)
    assert_allclose(a['activity'], b['activity'], atol=2.e-3, rtol=1.e-5)
    cp.testing.assert_array_equal(pcm._intermediates['q'], charge)
    assert gpu._point_epoch is epoch and gpu.with_solvent is pcm
    gpu._check_solved()


def test_legacy():
    from electrolites import raman_uks

    cpu = bench.solve('pbe')
    gpu = bench.solve('pbe', gpu=True)
    ref = vib.raman_derivative(cpu, step=.004, extrapolate=False)
    result = raman_uks.polarizability_derivative(gpu, dE=.004, conv_tol_grad=1.e-6)
    assert len(raman_uks.polarizability_derivative.cycles) == 13
    assert_allclose(result, ref, atol=2.e-5, rtol=1.e-6)
