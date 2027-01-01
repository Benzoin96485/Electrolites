"""Clock beats, coherent sampling, phase folding and shot noise."""
import numpy as np
import pytest
from scipy.special import jv

from benchmarks.aniso_sequential_readout import TRAIN, SLOPE, RMS, calibration, experiment
from electrolites.aniso_sequential_readout import (
    SequentialReadout, alias_hz, spectrum, _phases,
)


def test_clock_and_signed_beats():
    np.testing.assert_allclose([alias_hz(f, 50.) for f in (.996, 1., 1.004, .99, 1.01, 0.)],
                               [-4000., 0., 4000., -10000., -10000., 0.])
    assert alias_hz(.996, 49.) == pytest.approx(.996e6-49*1.e6/49.)
    assert alias_hz(.996, 50.25) == pytest.approx(.996e6-50*1.e6/50.25)
    assert len(_phases(.996, 50., 20000, 0.)) == 5
    assert len(_phases(.9960000001, 50., 20000, 0.)) == 20000
    # Preserve phase in a long near-locked acquisition.
    drift = _phases(.999999999999, 50., 200001, 1.)
    assert drift[-1] == pytest.approx(1.-2*np.pi*1.e-5, abs=1.e-13)


def test_resonance_and_bessel_harmonics():
    seq = experiment()
    assert calibration() == pytest.approx(3.61609542e-6, rel=1.e-8)
    assert np.ptp(seq.ideal(1., 1.e-7, 101, SLOPE)) == 0.
    # Jacobi-Anger expansion. At five samples per beat, the third
    # harmonic folds onto the second positive FFT bin.
    phase, b = .37, np.sqrt(2.)*RMS
    y = seq.ideal(.996, b, 20000, SLOPE, phase_rad=phase)
    f = TRAIN.response(.42, .996)[0]
    z = 2*np.pi*b*SLOPE*abs(f)
    t = phase-np.angle(f)-2*np.pi*(np.arange(len(y)) % 5)/5.
    ans = sum(2*(-1)**k*jv(2*k+1, z)*np.cos((2*k+1)*t) for k in range(9))
    np.testing.assert_allclose(-ans, y, atol=1.e-14)
    spec = spectrum(y, 50.)
    assert spec.resolution_hz == pytest.approx(1.)
    assert spec.frequency_hz[spec.amplitude.argmax()] == pytest.approx(4000.)
    assert spec.amplitude[8000]/spec.amplitude[4000] == pytest.approx(.0065, abs=1.e-5)


@pytest.mark.parametrize('n', [17, 18])
def test_parseval_nyquist_and_calibration(n):
    x = 2*np.pi*np.arange(n)/n
    sig = .2 + 4*np.cos(3*x)+.03*np.sin(x)+.04*np.cos(2*x)+.6*np.cos((n//2)*x)
    spec = spectrum(sig, 4.)
    assert spec.amplitude @ spec.amplitude == pytest.approx(np.mean(sig**2))
    assert spec.amplitude[-1] == pytest.approx(.6/(np.sqrt(2.) if n % 2 else 1.))
    mask = np.isin(np.arange(len(spec.amplitude)), [1, 2])
    val = spec.sensitivity(2.e-6, 3, mask)
    assert val == pytest.approx(2.e-6/4.*.05/np.sqrt(2.)*np.sqrt(n*4.e-6), rel=1.e-11)


@pytest.mark.parametrize('freq', [.996, .991234567891])
def test_individual_optical_readouts(freq):
    seq = experiment()
    phase = -.23
    result = seq.run(freq, 2.e-7, 13, phase_rad=phase, batch_size=6)
    direct = phase+2*np.pi*freq*50.*np.arange(13)
    expected = seq.sensor.run(TRAIN, .42, freq, 2.e-7, direct)
    np.testing.assert_allclose(np.exp(1j*result.phases_rad), np.exp(1j*direct), atol=1.e-11)
    np.testing.assert_allclose(result.photons, expected.photons, rtol=0., atol=2.e-11)
    if freq == .996:
        np.testing.assert_array_equal(result.photons[5:], result.photons[:-5])


def test_poisson_floor():
    out = experiment().run(.996, RMS*np.sqrt(2.), 20000)
    scale, bg = 2.e4, 200.
    counts = out.counts(scale, background=bg, seed=123)
    noise = counts-scale*out.photons-bg
    a = spectrum(noise, 50.).amplitude
    # E[|FFT|²] for independent counts is the sum of their variances.
    expected = 2.*(scale*out.photons.mean()+bg)/len(counts)
    assert np.mean(a[1:-1]**2) == pytest.approx(expected, rel=.04)
    assert 0.005 < out.spectrum().amplitude[8000]/out.spectrum().amplitude[4000] < .008


def test_rejections():
    seq = experiment()
    with pytest.raises(ValueError):
        SequentialReadout(seq.sensor, TRAIN, .42, 50., overhead_us=42.)
    with pytest.raises(ValueError, match='dark wait'):
        SequentialReadout(seq.sensor, TRAIN, .42, 50., overhead_us=10.)
    for bad in [-.1, np.nan, [1.], True]:
        with pytest.raises(ValueError):
            alias_hz(bad, 50.)
        with pytest.raises(ValueError):
            seq.run(.1, bad, 5)
    for shots in [True, 0, -1, 1.5]:
        with pytest.raises(ValueError):
            seq.run(.996, 1.e-6, shots)
    for signal in [[1.], [], [2.+1.j, 1.], [[1., 2.]]]:
        with pytest.raises(ValueError):
            spectrum(signal, 10.)
    spec = spectrum(np.arange(10), 10.)
    for k, noise in [(0, [1]), (5, [1]), (1, []), (1, [1]), (1, [0, 2]), (1, [2, 5])]:
        with pytest.raises(ValueError):
            spec.sensitivity(.1, k, np.isin(np.arange(6), noise))
