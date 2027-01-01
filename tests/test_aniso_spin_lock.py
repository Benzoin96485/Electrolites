"""Independent RF, microwave, optical, spectral-width and relaxation checks."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

from benchmarks.aniso_spin_lock import LOCK, MW, NUTATION, SLOPE, nv, width
from electrolites.aniso_spin_lock import (
    Passage, SpinLock, coherent, detection_limit, noise_density, quasistatic, relaxation,
)


def test_dressed_state_and_zero_limits():
    t = np.linspace(0., 60., 31)
    np.testing.assert_allclose(coherent(t, 7.5, 7.5, .046), np.sin(np.pi*.046*t)**2, atol=1.e-14)
    assert not coherent(t, 7.5, 7.5, 0.).any()
    delta, nu = 1.8, .052
    dressed = np.hypot(7.5, delta)
    for project in [True, False]:
        h = .5*np.array([[dressed-7.8, nu], [nu, 7.8-dressed]])
        if project:
            h[0, 1] = h[1, 0] = .5*nu*7.5/dressed
        p = [abs(expm(-2j*np.pi*h*x)[1, 0])**2 for x in t]
        result = coherent(t, 7.5, 7.8, nu, detuning_mhz=-delta, project=project)
        np.testing.assert_allclose(result, p, atol=5.e-14)
    assert width(0., 1.) == pytest.approx(.88589294)
    assert width(.000041*28.03, 300.)*1000 == pytest.approx(2.82365248)


def test_static_detuning_and_amplitude_averages():
    x, sigma = .76, .35
    t = 13.
    p = coherent(t, 7.5, 7.6, .05, detuning_mhz=x, sigma_mhz=sigma, nodes=256)

    def weight(z):
        return np.exp(-.5*z*z)/np.sqrt(2*np.pi)

    direct = quad(lambda z: weight(z)*coherent(t, 7.5, 7.6, .05,
                  detuning_mhz=x+sigma*z)[0], -10., 10., epsabs=1.e-13)[0]
    assert p[0] == pytest.approx(direct, abs=1.e-11)
    automatic = coherent(t, 7.5, 7.6, .05, detuning_mhz=x, sigma_mhz=sigma)
    np.testing.assert_allclose(automatic, p, atol=1.e-11, rtol=0.)
    average = quad(lambda z: weight(z)*np.sin(np.pi*t*(.05+.023*z))**2, -10., 10.)[0]
    assert quasistatic(t, .05, .023)[0] == pytest.approx(average, abs=1.e-12)


def test_sensitivity_and_noise():
    np.testing.assert_allclose(relaxation([0., 2000., 1.e8], 2000.), [0., .5-.5/np.e, .5])
    n = noise_density([2200., 1200.], SLOPE, t1_us=3400.)
    np.testing.assert_allclose(n*1.e9, [.19913158, .29749246], rtol=3.e-8)
    limits = detection_limit([15., 300.], [.029, .020], .45, SLOPE)*1.e9
    np.testing.assert_allclose(limits, [192.18899, 7.98021], rtol=1.e-6)
    # The weak field response is quadratic in nutation amplitude.
    signal = coherent(15., 7.5, 7.5, 1.e-5)
    assert detection_limit(15., signal, 1., 1.)[0] == pytest.approx(1.e-5, rel=1.e-7)


def _study(carrier):
    h = np.diag([0., carrier+.3, carrier+1.6])
    x = np.array([[0., 7., 3j], [7., 0., 0.], [-3j, 0., 0.]])
    z = np.array([[1., 0., 0.], [0., -3., 1.2], [0., 1.2, 2.]])
    gate = np.array([[2., .1j, 0.], [-.1j, .8, .1], [0., .1, .5]])
    return SimpleNamespace(h_mhz=h, _drive=np.stack([x, np.zeros_like(x), z]),
                           initial=np.diag([1., 0., 0.]), gate=gate, reference=2.)


def _direct(study, carrier, probe, duration, *, linear=False):
    # Time-domain Schrödinger equation in the laboratory frame, either
    # both microwave sidebands or only the component kept by the RWA.
    offsets = [2., 2., 0., 0., 0., 0., 2., 2.]
    amplitudes = [0., .45, .45, .32, .32, .45, .45, 0.]
    lengths = [.06]*3+[duration]+[.06]*3
    x, _, z = study._drive
    psi = np.array([1., 0., 0.], complex)
    clock = 0.
    for j, length in enumerate(lengths):
        def deriv(t, y):
            u = t/length
            freq = carrier+.12+offsets[j]+.5*u*(offsets[j+1]-offsets[j])
            angle = 2*np.pi*(clock+t*freq)
            b = amplitudes[j]*(1.-u)+amplitudes[j+1]*u
            if linear:
                mw = b*np.cos(angle)*x
            else:
                mw = .5*b*np.triu(x)*np.exp(1j*angle)
                mw = mw+mw.conj().T
            if j == 3:
                mw = mw+.12*z*np.cos(2*np.pi*probe*t+.73)
            return -2j*np.pi*(study.h_mhz+mw) @ y

        sol = solve_ivp(deriv, (0., length), psi, rtol=2.e-11, atol=1.e-13, method='DOP853')
        assert sol.success
        psi = sol.y[:, -1]
        clock += length*(carrier+.12+.5*(offsets[j+1]+offsets[j]))
    return np.outer(psi, psi.conj())


def _simulation(carrier, freq, duration):
    study = _study(carrier)
    s = SpinLock(study, carrier, Passage(.45, 2., .06))
    return s.run(duration, .32, freq, .12, phase_rad=.73, detuning_mhz=.12,
                 rf_steps=96, ramp_steps=64), study


def test_direct_rf_full_clock_and_dc():
    freq = [2.3, 0., 2.8]
    duration = [.981, .325, .123]
    result, study = _simulation(22., freq, duration)
    states = [_direct(study, 22., f, t) for f, t in zip(freq, duration, strict=True)]
    np.testing.assert_allclose(result.density, states, rtol=0., atol=4.e-8)
    np.testing.assert_allclose(result.photons, [np.trace(study.gate @ s).real for s in states],
                               atol=4.e-8, rtol=0.)
    np.testing.assert_allclose(result.contrast, 1.-result.photons/2.)


def test_microwave_rwa_limit():
    errors = []
    for carrier in (22., 220.):
        result, study = _simulation(carrier, 2.3, .181)
        rho = _direct(study, carrier, 2.3, .181, linear=True)
        errors.append(np.max(abs(result.density[0]-rho)))
    assert errors[1] < .2*errors[0]
    assert errors[1] < .005


def test_adiabatic_passage_and_longitudinal_factor():
    model = nv(initial=np.diag([0., 1., 0.]))
    t = np.arange(0., 60.01, 3.)
    out = model.run(t, LOCK*MW, LOCK, 2.*NUTATION/SLOPE)
    expected = coherent(t, LOCK, LOCK, NUTATION)
    p = out.density[:, 0, 0].real
    np.testing.assert_allclose(p, expected, atol=.002, rtol=0.)
    assert p[0] < 2.e-6
    # On a purely axial model, fluorescence loss is proportional to flips.
    assert np.corrcoef(out.contrast, expected)[0, 1] > .99998
    assert np.min(np.linalg.eigvalsh(out.density)) > -1.e-10


def test_invalid_inputs():
    model = nv()
    for kwargs in [dict(backend='xx'), dict(rf_steps=1), dict(ramp_steps=0),
                   dict(detuning_mhz=-4000.), dict(batch_size=False)]:
        with pytest.raises(ValueError):
            model.run(.1, 1.e-4, .01, .01, **kwargs)
    with pytest.raises(ValueError):
        model.run(-1., 1.e-4, .01, .01)
    for bands in [[0, 1], [0, 0, 0], [0, 1, 0], [0., 1., 1.]]:
        with pytest.raises(ValueError):
            SpinLock(_study(22.), 22., Passage(.01), bands=bands)
    sample = _study(22.)
    sample.h_mhz[1, 1] = sample.h_mhz[2, 2]
    with pytest.raises(ValueError, match='degenerate'):
        SpinLock(sample, 22., Passage(.01), bands=[0, 0, 1])
    with pytest.raises(ValueError):
        SpinLock(sample, 22., Passage(.01), rf_operator_mhz_t=1j*np.eye(3))
    with pytest.raises(ValueError):
        noise_density(3000., SLOPE, t1_us=1000.)
    with pytest.raises(ValueError):
        detection_limit(1., .1, 0., SLOPE)
    with pytest.raises(ValueError):
        coherent(1., 0., .1, .1)
    with pytest.raises(ValueError):
        relaxation(1., 0.)
