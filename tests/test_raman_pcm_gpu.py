"""Device solute Raman response in equilibrium Gaussian dielectric models."""
import pytest
from numpy.testing import assert_allclose

from benchmarks import raman_pcm as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['COSMO-ri-j', 'IEF-PCM-direct', 'SS(V)PE-ri-jk',
                                  'pbe', 'tpssh', 'cam'])
def test_match(name):
    cpu = bench.solve(name)
    gpu = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    pcm = gpu.with_solvent
    q = pcm._intermediates['q_sym'].copy()
    fit = getattr(gpu, 'with_df', None)
    cache = fit._cderi if fit is not None else None
    a, b = [vib.raman(mf, extrapolate=False) for mf in (cpu, gpu)]
    assert b['backend'] == 'gpu'
    assert len(b['cycles']) == 13 and b['residual'] <= 2.e-11
    assert_allclose(a['frequency'], b['frequency'], atol=.02, rtol=1.e-6)
    assert_allclose(a['derivative'], b['derivative'], atol=2.e-5, rtol=1.e-6)
    assert_allclose(a['activity'], b['activity'], atol=2.e-3, rtol=1.e-5)
    cp.testing.assert_array_equal(q, pcm._intermediates['q_sym'])
    if fit is not None:
        assert gpu.with_df is fit and gpu.with_df._cderi is cache
