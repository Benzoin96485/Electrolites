"""Track real TD moments with independent choices of electronic and spectral backend."""
import numpy as np
import pytest

import electrolites
from benchmarks import rraman_thermal as thermal
from electrolites import rraman as rr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name,origin,gpu,backend', [
    ('h2', 'ground', True, 'cpu'), ('h2', 'ground', False, 'gpu'),
    ('h2o', 'excited', True, 'gpu'), ('mixj', 'ground', True, 'gpu')])
def test_thermal_electronic_and_spectral_backends(name, origin, gpu, backend):
    electrolites.enable('rraman')
    ref = thermal.td_surface(name, gpu=False, backend='cpu', origin=origin)
    result = thermal.td_surface(name, gpu=gpu, backend=backend, origin=origin)
    assert result['backend'] == ('gpu' if gpu else 'cpu')
    assert result['spectral_backend'] == backend
    assert np.min(abs(result['ht_overlaps'])) > .7
    np.testing.assert_array_equal(result['ht_roots'], ref['ht_roots'])
    phase = np.sign(ref['transition_dipole'] @ result['transition_dipole'])
    np.testing.assert_allclose(result['dipole_derivative'], phase*ref['dipole_derivative'], atol=2e-5)
    for key in ('activity', 'intensity', 'weighted_polarizability'):
        assert thermal.relative(result[key], ref[key]) < (4e-4 if gpu else 1e-10)


def test_device_arrays_and_nondefault_stream():
    kw = thermal.example()
    ref = rr.spectrum(**kw, resolve=True)
    grid = np.linspace(-2100., 2100., 1801)
    with cp.cuda.Stream(non_blocking=True):
        arrays = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in kw.items()}
        result = rr.spectrum(**arrays, resolve=True, backend='gpu')
        trace = rr.profile(result, cp.asarray(grid), gamma=4., sigma=1.3, backend='gpu')
    for key in ('activity', 'weighted_polarizability', 'duschinsky', 'laser', 'intensity'):
        assert isinstance(result[key], np.ndarray)
        np.testing.assert_allclose(result[key], ref[key], rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(trace, rr.profile(ref, grid, gamma=4., sigma=1.3), rtol=2e-10)


def test_uniform_zoom_scan_and_duplicates():
    # A mixed-surface trace with a long uniform grid uses the chirp transform.
    kw = dict(thermal.example(), temperature=110., laser=np.linspace(16000., 25500., 1501),
              dipole_derivative=None, gamma=78., sigma=0., thermal_tol=1e-6)
    r = rr.spectrum(**kw, resolve=True, backend='gpu')
    sub = [0, 831, 830, 831, -1]
    ref = rr.spectrum(**dict(kw, laser=kw['laser'][sub]), resolve=True)
    np.testing.assert_allclose(r['weighted_polarizability'][sub], ref['weighted_polarizability'],
                               rtol=2e-9, atol=2e-9)


def test_cuda_spectral_kernels_do_not_call_cpu_propagators(monkeypatch):
    from scipy import special
    from electrolites import _asa_modes, _vibronic, vibronic

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected host spectrum kernel in a CUDA call')

    monkeypatch.setattr(rr, '_propagator', forbidden)
    monkeypatch.setattr(_asa_modes.Transitions, 'correlation', forbidden)
    monkeypatch.setattr(_vibronic, 'gaussian', forbidden)
    monkeypatch.setattr(vibronic, '_fourier', forbidden)
    monkeypatch.setattr(special, 'voigt_profile', forbidden)
    cold = rr.spectrum([740.], [.5], 19000., [.42, 0., 0.], backend='gpu')
    hot = rr.spectrum(**thermal.example(), backend='gpu')
    for result in (cold, hot):
        trace = rr.profile(result, np.linspace(-2000., 2000., 101), sigma=2., backend='gpu')
        assert np.isfinite(trace).all() and trace.max() > 0.
