"""RI-J solute Raman in vacuum and C-PCM, including legacy GPU drivers."""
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


@pytest.mark.parametrize('name', ['water', 'nh2-pcm', 'pbe0', 'cam'])
def test_modes(name):
    cpu = bench.solve(name)
    gpu = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    fit = gpu.with_df
    cache = fit._cderi
    ref, result = [vib.raman(obj, extrapolate=False) for obj in (cpu, gpu)]
    assert result['backend'] == 'gpu'
    assert_allclose(result['frequency'], ref['frequency'], atol=.02, rtol=1.e-6)
    assert_allclose(result['derivative'], ref['derivative'], atol=2.e-5, rtol=1.e-6)
    assert_allclose(result['activity'], ref['activity'], atol=2.e-3, rtol=1.e-5)
    assert gpu.with_df is fit and fit._cderi is cache


def test_legacy_uk_ri():
    from electrolites import raman_uks

    cpu = bench.solve('nh2')
    gpu = bench.solve('nh2', gpu=True)
    ref = vib.raman(cpu, step=.0025, extrapolate=False)
    freq, activity, dep = raman_uks.eval_raman_intensity(gpu)
    assert len(raman_uks.polarizability_derivative.cycles) == 13
    real = ref['frequency']
    assert_allclose(freq, np.where(real < 0, -1j*real, real), atol=.02, rtol=1.e-6)
    assert_allclose(activity, ref['activity'], atol=2.e-3, rtol=1.e-5)
    assert_allclose(dep, ref['depolarization'], atol=1.e-5, rtol=1.e-6)


def test_legacy_ief_pcm():
    from electrolites import raman_uks
    from benchmarks import raman_pcm

    name = 'IEF-PCM-ri-j'
    cpu = raman_pcm.solve(name)
    gpu = raman_pcm.solve(name, gpu=True)
    ref = vib.raman_derivative(cpu, step=.004, extrapolate=False)
    da = raman_uks.polarizability_derivative(gpu, dE=.004, conv_tol_grad=1.e-6)
    assert len(raman_uks.polarizability_derivative.cycles) == 13
    assert_allclose(da, ref, atol=2.e-5, rtol=1.e-6)
