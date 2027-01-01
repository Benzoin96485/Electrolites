"""Pulsed ENDOR against full phase cycles, independent ODEs and measurements."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from benchmarks import aniso_endor as bench
from electrolites import aniso, aniso_endor as end, aniso_hyperfine_epr as hf

Z = bench.Z


def test_silicon_donor_frequency_and_pulse_width():
    s, r = bench.phosphorus_spectrum()
    expected, mw = bench.breit_rabi()
    assert_allclose(np.diff(s.energies_mhz)[::2], expected, rtol=1.e-12)
    assert_allclose(s.energies_mhz[-1], mw, rtol=1.e-12)
    assert .999 < s.band_overlap <= 1.
    # Independent spectroscopy. The measured line is 52.475 MHz
    # with 60 kHz width and a 13 microsecond RF pi pulse.
    peak = r.rf_mhz[r.contrast.argmax()]
    assert abs(peak-52.475) < .0015
    assert abs(peak-(bench.SI_A/2-bench.SI_FIELD*bench.SI_GAMMA)) > .35
    assert abs(bench.width(r)-.060) < .002
    assert .99 < r.contrast.max() < 1.
    fine, f = bench.phosphorus_spectrum(64)
    assert_allclose(f.contrast, r.contrast, atol=5.e-7)
    assert_allclose(fine.rf_pi_t(2, 3, 13.), .000250751753)
    # Suppressing the electron term changes the Rabi calibration.
    sys = bench.phosphorus()
    bare = end.Spectrometer(sys, s.field_t, mw, 4.5, rf_drive=sys.nuclear[0])
    assert bare.rf_pi_t(2, 3, 13.) > 8*s.rf_pi_t(2, 3, 13.)


@pytest.mark.parametrize('tag,center', [('nh2', 33.05602457), ('nh2-manual', 53.45593016)])
def test_native_multinuclear_tensor_inputs(tag, center):
    _, a = bench.nh2(tag, 32)
    s, b = bench.nh2(tag, 64)
    assert s.band_overlap > .999
    assert b.contrast.argmax() == 1
    assert abs(b.rf_mhz[1]-center) < 1.e-7
    assert b.contrast[1] > .98
    assert_allclose(a.contrast, b.contrast, atol=1.e-7)


def test_ideal_mims_blind_spots():
    for tau in (0., .05, .125, .25, .375, .5, .625, .75, 1.):
        assert_allclose(bench.suppression(tau), np.sin(2*np.pi*tau)**2, atol=3.e-7)
    # No hyperfine interaction leaves the electron echo unchanged
    # by a nuclear rotation even with finite microwave pulses.
    s = bench.weak(a=0.)
    for method, opts in [(s.mims, dict(pi2_us=.015)), (s.davies, dict(prep_us=.1, echo_pi_us=.04))]:
        r = method([13., 14.9, 16.], tau_us=.257, rf_us=.41, rf_b1_t=.01, **opts)
        assert_allclose(r.contrast, 0., atol=1.e-11)


def test_selective_davies_preparation():
    a = 4.
    b = .35
    sys = hf.from_tensors(.5, [hf.Nucleus(.5, bench.GN_H, [0., 0., a])], g=2.)
    s = end.Spectrometer(sys, b*Z, 2*end.MUB_MHZ_T*b+a/2, 6., rf_drive=sys.nuclear[0])
    # The detuned line executes exactly two turns during each pi
    # pulse and one turn during the pi/2 pulse of the readout.
    t = np.sqrt(4.-.25)/a
    f = s.energies_mhz[1]-s.energies_mhz[0]
    # Approach a selective RF swap with a long, weak pulse.
    opts = dict(rf_mhz=f, echo_pi_us=t, tau_us=.3, rf_us=32., rf_b1_t=s.rf_pi_t(0, 1, 32.))
    selective = s.davies(prep_us=t, **opts)
    broad = s.davies(prep_us=0., **opts)
    p = s.populations
    assert_allclose(selective.contrast, 1.-(p[0]-p[1])/(p[0]-p[2]), atol=1.e-6)
    assert abs(broad.contrast[0]) < .005
    assert_allclose(s.microwave_pi_t(t), 1./(4*end.MUB_MHZ_T*t))


def _phase_cycle(s, mims, rf, b1, duration, phase, tau, phases):
    """Direct integration and a full 5 by 5 by 5 microwave phase cycle."""
    n = s.band_size
    a = s.mw_interband_mhz_t
    scale = np.linalg.norm(a, 2)
    e = s.energies_mhz.copy()
    e[n:] -= s.microwave_mhz
    h = np.diag(e)
    d = s.rf_operator_mhz_t.copy()
    d[:n, n:] = 0.
    d[n:, :n] = 0.

    def rhs(t, x):
        k = h+2*b1*np.cos(2*np.pi*rf*t+phase)*d
        return -2j*np.pi*(k @ x.reshape(h.shape)).ravel()

    gate = solve_ivp(rhs, (0., duration), np.eye(2*n, dtype=complex).ravel(),
                     method='DOP853', rtol=1.e-12, atol=1.e-14)
    assert gate.success
    pulse = gate.y[:, -1].reshape(h.shape)
    free = expm(-2j*np.pi*tau*h)
    per = 2*np.pi/5
    angles = (.5, .5, .5) if mims else (1., .5, 1.)
    widths = (.017,)*3 if mims else (.08, .015, .03)
    # Select Fourier characters of the three microwave phases.
    character = (1, -1, -1) if mims else (0, 1, -2)
    bank = []
    for angle, width, start in zip(angles, widths, phases, strict=True):
        row = []
        for index in range(5):
            cmd = angle*np.pi*np.exp(-1j*(start+index*per))*a/(2*scale)
            op = np.block([[np.zeros_like(a), cmd.conj().T], [cmd, np.zeros_like(a)]])
            row.append(expm(-1j*(op+2*np.pi*width*h)))
        bank.append(row)
    result = 0.j
    for k in product(range(5), repeat=3):
        u, v, w = (row[ix] for row, ix in zip(bank, k, strict=True))
        if mims:
            gate = free @ w @ pulse @ v @ free @ u
        else:
            gate = free @ w @ free @ v @ pulse @ u
        rho = gate @ np.diag(s.populations) @ gate.conj().T
        result += np.exp(1j*per*np.dot(character, k))*np.trace(a @ rho[:n, n:])/scale
    return result/125.


@pytest.mark.parametrize('mims', [False, True])
def test_phase_projection_and_rf_propagation(mims):
    a = np.array([[1.1, -1.3, .2], [.7, .5, .1], [-1.1, .75, 2.35]])
    sys = hf.from_tensors(.5, [hf.Nucleus(.5, bench.GN_H, a)], g=[1.98, 2.02, 2.01])
    s = end.Spectrometer(sys, .35*Z, 2.01*end.MUB_MHZ_T*.35, 5.,
                         microwave_axis=[.2, 1., 0.], rf_axis=[1., -.3, .1])
    phases = (.12, .4, -.73)
    args = dict(tau_us=.196, rf_us=.643, rf_b1_t=.004, phases=phases, rf_phase=.32)
    if mims:
        r = s.mims([14.123, 16.], pi2_us=.017, steps=128, **args)
    else:
        r = s.davies([14.123, 16.], prep_us=.08, echo_pi_us=.03, steps=128, **args)
    for k, f in enumerate(r.rf_mhz):
        exact = _phase_cycle(s, mims, f, .004, .643, .32, .196, phases)
        assert_allclose(r.echo[k], exact, atol=2.e-11, rtol=2.e-9)
    assert_allclose(r.reference, _phase_cycle(s, mims, 14.123, 0., .643, .32, .196, phases),
                    atol=2.e-12, rtol=0.)


def test_degenerate_basis_and_spatial_covariance():
    sys = bench.phosphorus()
    m = sys.model
    rng = np.random.default_rng(17)
    u = np.eye(4, dtype=complex)
    u[1:, 1:] = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    assert_allclose(m.energies_cm[1:], m.energies_cm[1])
    rot = Rotation.from_rotvec([.2, .51, -.3]).as_matrix()

    def op(v):
        return np.einsum('ab,...bij->...aij', rot, u.conj().T @ v @ u)

    alt = hf.System(aniso.SpinOrbitModel(m.energies_cm, op(m.spin), op(m.orbital)),
                    op(sys.electron), op(sys.nuclear))
    x, y = np.eye(3)[:2]
    s = end.Spectrometer(sys, .34*Z, 9570., 4., rf_axis=y)
    t = end.Spectrometer(alt, .34*rot @ Z, 9570., 4., microwave_axis=rot @ x, rf_axis=rot @ y)
    opts = dict(rf_mhz=[52., 52.5], tau_us=.21, rf_us=1.8, rf_b1_t=.0008, pi2_us=.013)
    one, two = s.mims(**opts), t.mims(**opts)
    assert_allclose(one.reference, two.reference, atol=2.e-12)
    assert_allclose(one.echo, two.echo, atol=2.e-12)


def test_spectator_degeneracy():
    # An uncoupled spin with zero moment doubles each level. The echo is
    # unchanged but an individual transition element depends on the basis.
    sys = hf.from_tensors(.5, [hf.Nucleus(.5, bench.GN_H, [0., 0., 2.]),
                               hf.Nucleus(.5, 0., 0.)], g=2.)
    bare = bench.weak()
    s = end.Spectrometer(sys, .35*Z, bare.microwave_mhz, 6., rf_drive=sys.nuclear[0])
    with pytest.raises(ValueError, match='nondegenerate'):
        s.rf_pi_t(0, 2, 8.)
    opts = dict(rf_mhz=[14., 15., 16.], tau_us=.18, rf_us=1.5, rf_b1_t=.004)
    assert_allclose(s.mims(**opts).echo, bare.mims(**opts).echo, atol=1.e-12)


def test_degenerate_line_and_bad_inputs():
    sys = bench.phosphorus()
    for b, carrier in [(0., 9500.), (.001, 20.), (.35, 10.), (.35, np.nan)]:
        with pytest.raises(ValueError):
            end.Spectrometer(sys, b*Z, carrier, 5.)
    with pytest.raises(ValueError, match='Zeeman slopes'):
        end.Spectrometer(hf.from_tensors(1., [hf.Nucleus(.5, 5., .5)]), .35*Z, 9500., 4.)
    s = bench.weak()
    for pair in [(1, 1), (-1, 1), (0, 2), (0, 4)]:
        with pytest.raises(ValueError):
            s.rf_pi_t(*pair, 5.)
    opts = dict(tau_us=.23, rf_mhz=14., rf_us=2., rf_b1_t=.001)
    off = s.mims(**dict(opts, rf_b1_t=0.))
    assert_array_equal(off.difference, 0.)
    assert_array_equal(off.contrast, 0.)
    for invalid in [dict(tau_us=-1.), dict(rf_mhz=0.), dict(rf_mhz=9500.), dict(rf_b1_t=-1.),
                    dict(pi2_us=1.e-7), dict(steps=1), dict(steps=True), dict(phases=[0., 1.])]:
        with pytest.raises(ValueError):
            s.mims(**(opts | invalid))
    with pytest.raises(ValueError, match='normalize'):
        _ = end.Echo(np.ones(1), np.ones(1), 0.j).contrast
