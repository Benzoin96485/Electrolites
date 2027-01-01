"""Device path summation and thermal RIXS maps with complex moments."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import adc_rixs_vibronic as checks
from electrolites import adc_rixs_vibronic as rv

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def _inputs():
    rng = np.random.default_rng(29)

    def complex_array(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    sample = checks.model([525., 525., 526.], [8., 8.], complex_array(3, 3), complex_array(2, 3, 3),
                          cg=((0, 1), (2,)), vg=((0, 1),))
    # A degenerate vibrational shell on a degenerate electronic level.
    h = rv.Harmonic([750., 750.], [[.3, -.6], [.3, -.6], [.7, .1]], [[.1, -.6]]*2,
                    core_frequency=[[905., 905.], [905., 905.], [950., 1130.]],
                    valence_rotation=[[[.8, -.6], [.6, .8]]]*2)
    x = np.linspace(524.5, 526.2, 8)
    opts = dict(gamma_ev=[.3, .3, .5], max_initial=1, temperature=505.,
                max_final=2, max_core=7, include_ground=True)
    return sample, h, x, opts


def test_complex_amplitudes(monkeypatch):
    sample, h, x, opts = _inputs()
    cpu = rv.amplitudes(sample, h, x, **opts)
    sample['backend'] = 'gpu'
    seen = []
    products = rv.maps._products

    def device(xp, a, b, *args):
        assert xp is cp and isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray)
        seen.append(a.shape)
        return products(xp, a, b, *args)

    monkeypatch.setattr(rv.maps, '_products', device)
    gpu = rv.amplitudes(sample, h, x, block_size=2, **opts)
    assert seen and gpu['backend'] == 'gpu'
    for key in ('tensor', 'line_ev', 'core_coverage', 'final_coverage', 'initial_weight'):
        assert_allclose(cpu[key], gpu[key], atol=1.e-11, rtol=1.e-12)


POL = np.array([[1., -1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)


@pytest.mark.parametrize('selector', [{}, dict(polarization=POL), dict(angle_deg=38.),
                                      dict(polarization=POL, orientational_average=True)])
@pytest.mark.parametrize('axis', ['loss_ev', 'emission_ev'])
def test_device_line_maps(monkeypatch, axis, selector):
    sample, h, x, opts = _inputs()
    y = np.linspace(-.5, 10., 87)
    opts.update({axis: y if axis == 'loss_ev' else 525.-y}, fwhm_ev=[.15, .3, .3], **selector)
    cpu = rv.spectrum(sample, h, x, **opts)
    strength = rv.maps._strength
    sizes = []

    def device(terms, prop):
        assert isinstance(terms, cp.ndarray) and isinstance(prop, cp.ndarray)
        sizes.append(terms.shape[1])
        return strength(terms, prop)

    monkeypatch.setattr(rv.maps, '_strength', device)
    gpu = rv.spectrum(sample, h, x, device='gpu', block_size=4, **opts)
    assert set(sizes) == {2, 4}
    for name in ('total', 'direct', 'interference'):
        assert_allclose(cpu[name], gpu[name], atol=1.e-10, rtol=1.e-11)
