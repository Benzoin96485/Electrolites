"""All-optical pulse timing, signed fields and independent time integration."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from benchmarks.aniso_odmr import RATES, Rates, X, Y, Z, hf, triplet
from benchmarks.aniso_optical_fid import (
    archived_spectrum, exact, field, historical, nitrogen15, sequence, van_vleck,
)
from electrolites.aniso_optical_fid import FID, OpticalFID
from electrolites.aniso_optical_polarization import Polarizer


def test_direct_ode_and_switched_fields():
    # A small frequency scale permits a high accuracy explicit integrator.
    g = triplet(3., nuclei=(hf.Nucleus(.5, -.28, [1., 1.3, 2.4]),))
    e = triplet(1., nuclei=(hf.Nucleus(.5, -.28, [-3., -.6, .7]),))
    m = Polarizer(g, e, RATES, transfer='coherent')
    a = OpticalFID(m, 21., .19, (.011, .073), wait_us=.027, readout_per_us=17.)
    b = np.array([X, Y, Z])*1.e-4
    t = np.array([.13, 0., .043, .13])
    ket = np.kron([1., 0., 1j], [0., 1.])/np.sqrt(2.)
    state = np.outer(ket, ket.conj())
    z = a.run(b, t, pump_field_t=-b[1], readout_field_t=b[2], initial=state, batch_size=2)
    init = m._matrix(-b[1], 21.)
    read = m._matrix(b[2], 17.)
    solve = dict(method='DOP853', rtol=1.e-11, atol=1.e-13)

    def light(x):
        return np.r_[read @ x[:-1], m._model._light @ x[:-1]]

    prepared = solve_ivp(lambda _, x: init @ x, (0., .19), m._initial(state), **solve).y[:, -1]
    for i, f in enumerate(b):
        dark = m._matrix(f, 0.)
        trajectory = solve_ivp(lambda _, x: dark @ x, (0., .2), prepared,
                               dense_output=True, **solve).sol
        for j, delay in enumerate(t):
            y = trajectory(.027+delay)
            gate = solve_ivp(lambda _, x: light(x), (0., .073), np.r_[y, 0.],
                             t_eval=[.011, .073], **solve)
            assert z.photons[i, j] == pytest.approx(np.diff(gate.y[-1].real)[0], abs=2.e-11)
        ground, _, shelf = m._model._unpack(trajectory(.027))
        assert z.prepared.ground.probability[i] == pytest.approx(np.trace(ground).real)
        assert z.shelf_probability[i] == pytest.approx(np.trace(shelf).real)


def test_shelf_and_gate_additivity():
    m = nitrogen15()
    b = field(540., 1.)

    def counts(gate, wait):
        return OpticalFID(m, 22.12, 3., gate, wait_us=wait).run(b, np.arange(21)*.5)

    out = counts((0., .35), .29)
    first = counts((0., .08), .29)
    second = counts((.08, .35), .29)
    np.testing.assert_allclose(first.photons+second.photons, out.photons, atol=1.e-10)
    # A 290 ns dark period leaves substantial occupation of the singlet.
    assert .47 < out.shelf_probability[0] < .49
    assert out.photons[0, 0] < .85*out.photons[0, 4]
    longer = counts((0., .35), 1.29)
    np.testing.assert_allclose(longer.photons[0, :-2], out.photons[0, 2:], atol=2.e-10)
    assert longer.shelf_probability[0] == pytest.approx(out.shelf_probability[0]*np.exp(-1.6))


def test_no_spin_selectivity_and_nonuniform_scan():
    rates = Rates(42., 0., 0., 1., 1.)
    m = nitrogen15(rates=rates)
    t = np.array([1., 0., .015, .5])
    out = OpticalFID(m, 8., .07, (.01, .31)).run(field(498., 1.2), t)
    p = 8./50.
    e = p*(1.-np.exp(-50.*.07))*np.exp(-42.*t)
    exact_counts = 42.*(.3*p+(e-p)*(np.exp(-.5)-np.exp(-15.5))/50.)
    np.testing.assert_allclose(out.photons[0], exact_counts, atol=1.e-10)
    np.testing.assert_allclose(out.shelf_probability, 0., atol=1.e-14)
    with pytest.raises(ValueError):
        out.spectrum()


def test_spectrum_scaling_and_zero_padding():
    t = np.arange(100)*.2
    y = np.array([2.+.1*np.sin(2*np.pi*1.15*t), 1.-.2*(-1.)**np.arange(100)])
    out = FID(t, y, None, None)
    for n in (100, 500):
        f, c = out.spectrum(nfft=n)
        assert f[c[0].argmax()] == pytest.approx(1.15)
        assert c[0].max() == pytest.approx(.1)
        # With padding, neighboring bins include leakage from both copies
        # of the Nyquist line. Its own nonduplicated bin has factor two.
        assert f[-1] == pytest.approx(2.5)
        assert c[1, -1] == pytest.approx(.4)
        if n == 100:
            assert c[1].argmax() == n//2
    with pytest.raises(ValueError):
        out.spectrum(nfft=99)
    with pytest.raises(ArithmeticError):
        FID(t, np.zeros_like(y), None, None).spectrum()


def test_15n_precession_and_axial_suppression():
    b = field(540., [1., 0., -1.])
    f = sequence(wait=5.).run(b, np.arange(1001)*.1)
    freq, contrast = f.spectrum(nfft=16384)
    band = (freq > .2) & (freq < .3)
    k = freq[band][np.argmax(contrast[:, band], axis=1)]
    bx, _, bz = b[0]*1.e4
    value = exact(bx, bz)
    assert value == pytest.approx(252.19259, abs=1.e-5)
    assert abs(k[0]*1.e3-value) < .4
    assert contrast[0, band].max() > 50.*contrast[1, band].max()
    np.testing.assert_allclose(f.photons[0], f.photons[2], atol=1.e-9)
    assert van_vleck(bx, bz) == pytest.approx(252.66041, abs=1.e-5)
    assert van_vleck(10.6, np.sqrt(540.**2-10.6**2)) > 256.


def test_archived_control_and_positivity():
    # First archived BfieldMap pixel, Fig. 2a. Plot output is rounded here.
    field_t = np.array([[23.66191323, 0., 533.92943318]])*1.e-4
    f, c, _ = archived_spectrum(historical(field_t))
    assert f[0] == pytest.approx(321.8181818)
    assert c[0] == pytest.approx(.01278132, abs=1.e-8)
    assert abs(archived_spectrum(historical(field_t, projected=False))[1][0]-c[0]) > 1.e-4
    # A coherent +/-1 excited superposition in a frame with no precession.
    # Diagonal-only losses k produce a negative eigenvalue at any t>0.
    t = .01
    rho = .5*np.ones((2, 2))*np.exp(-63.2*t)
    rho[np.diag_indices(2)] *= np.exp(-60.7*t)
    assert np.linalg.eigvalsh(rho).min() < -.1
    iso = triplet(0., nuclei=(hf.Nucleus(.5, 0., 0.),))
    model = Polarizer(iso, iso, Rates(63.2, 10.8, 60.7, .8, .4), transfer='coherent')
    x = model._initial(None)*0.
    ket = np.kron([1., 0., 1.], [1., 0.])/np.sqrt(2.)
    x[36:72] = np.outer(ket, ket).ravel()
    _, excited, _ = model._model._unpack(expm(t*model._matrix(0.*Z, 0.)) @ x)
    np.testing.assert_allclose(excited, np.outer(ket, ket)*np.exp(-(63.2+60.7)*t), atol=1.e-13)


def test_validation():
    m = nitrogen15()
    for pump, init, gate in [(0., 3., (0., 1.)), (3., -1., (0., 1.)), (2., 3., (1., 0.)),
                             (3., 1., [.1]), (1., .1, (0., 0.))]:
        with pytest.raises(ValueError):
            OpticalFID(m, pump, init, gate)
    f = sequence()
    for bad in [dict(initial=np.eye(3)), dict(batch_size=0), dict(backend='else'),
                dict(pump_field_t=[0., 0.]), dict(readout_field_t=np.zeros((2, 2)))]:
        with pytest.raises(ValueError):
            f.run(X, [.1], **bad)
    for bad in [-.1, [], [.3, np.nan], [[1.]]]:
        with pytest.raises(ValueError):
            f.run(X, bad)


def test_large_regular_grid_crosses_state_buffer():
    # More than 2^13 states in one 76-dimensional scan.
    out = sequence().run(field(540., .8), .13+np.arange(16601)*.001)
    idx = np.array([0, 8191, 8192, 16383, 16384, 16600])
    direct = sequence().run(field(540., .8), out.delay_us[idx])
    np.testing.assert_allclose(out.photons[:, idx], direct.photons, rtol=0., atol=2.e-9)
