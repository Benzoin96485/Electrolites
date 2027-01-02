"""Direct and fitted KS quadrature motion in GPU Raman activities."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import raman_rij as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name,only', [('pbe0', None), ('cam', False),
                                       ('pbe', False), ('tpssh', None)])
def test_modes(name, only):
    cpu = bench.solve(name, only=only)
    gpu = bench.solve(name, only=only, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    coords = gpu.grids.coords.copy()
    weights = gpu.grids.weights.copy()
    ref, result = [vib.raman(obj, extrapolate=False) for obj in (cpu, gpu)]
    assert result['backend'] == 'gpu'
    assert_allclose(result['frequency'], ref['frequency'], atol=.02, rtol=1.e-6)
    assert_allclose(result['derivative'], ref['derivative'], atol=2.e-5, rtol=1.e-6)
    assert_allclose(result['activity'], ref['activity'], atol=2.e-3, rtol=1.e-5)
    cp.testing.assert_array_equal(coords, gpu.grids.coords)
    cp.testing.assert_array_equal(weights, gpu.grids.weights)


@pytest.mark.parametrize('name,only', [('pbe0', None), ('pbe', False)])
def test_legacy(name, only):
    from electrolites import raman_uks

    cpu = bench.solve(name, only=only)
    gpu = bench.solve(name, only=only, gpu=True)
    ref = vib.raman(cpu, step=.0025, extrapolate=False)
    freq, activity, dep = raman_uks.eval_raman_intensity(gpu)
    assert len(raman_uks.polarizability_derivative.cycles) == 13
    real = ref['frequency']
    assert_allclose(freq, np.where(real < 0, -1j*real, real), atol=.02, rtol=1.e-6)
    assert_allclose(activity, ref['activity'], atol=2.e-3, rtol=1.e-5)
    assert_allclose(dep, ref['depolarization'], atol=1.e-5, rtol=1.e-6)
