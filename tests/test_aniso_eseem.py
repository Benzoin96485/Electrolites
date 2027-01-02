"""Coherent envelopes, full phase cycling, spectroscopy and CAS operators."""
from dataclasses import replace
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf.data import nist
import pytest
from scipy.linalg import expm

from benchmarks import aniso_eseem as bench
from electrolites import aniso, aniso_endor as end, aniso_eseem as es, aniso_hyperfine_epr as hf


@pytest.mark.parametrize('a,sign', [(4., 1), (40., -1)])
def test_analytical_envelopes_and_signed_quadrants(a, sign):
    t = np.arange(256)*.01
    tau = .042
    s, f, g, _ = bench.pair(a)
    assert_allclose(np.diff(s.energies_mhz)[::2], [f, g], atol=2.e-10)
    two, three = bench.pair_formula(a, t, tau)
    assert_allclose(es.hahn(s, t).normalized.real, two, atol=8.e-12, rtol=0.)
    stim = es.stimulated(s, t, tau_us=tau)
    assert_allclose(stim.normalized.real, three, atol=8.e-12, rtol=0.)
    trace = es.hyscore(s, t, t, tau_us=tau)
    peak, height = bench.peak(trace, sign=sign)
    assert_allclose(peak, [sign*f, g], atol=.05)
    assert height > 12*bench.peak(trace, sign=-sign)[1]


def test_blind_spots_and_uncoupled_axes():
    s, f, g, k = bench.pair(4.)
    t = np.arange(100)*.006
    # At tau = 1/f the g modulation vanishes, but the f modulation remains.
    y = es.stimulated(s, t, tau_us=1./f).normalized.real
    assert_allclose(y, 1-k*np.sin(np.pi*g/f)**2*np.sin(np.pi*f*t)**2, atol=2.e-11)
    assert_allclose(es.stimulated(s, t, tau_us=0.).normalized, 1., atol=1.e-12)
    static, *_ = bench.pair(4., b=0.)
    assert_allclose(es.hahn(static, t).normalized, 1., atol=1.e-12)
    assert_allclose(es.hyscore(static, t, t[:40], tau_us=.22).normalized, 1., atol=1.e-12)


def _cycled(s, angles, widths, phases, changes, waits, scale):
    """Full propagators and all 5^N pulse phases, no intermediate projection."""
    n = s.band_size
    m = s.mw_interband_mhz_t/scale
    e = s.energies_mhz.copy()
    e[n:] -= s.microwave_mhz
    drift = 2*np.pi*np.diag(e)
    step = 2*np.pi/5.
    gates = []
    for theta, width, phase, wait in zip(angles, widths, phases, waits, strict=True):
        free = expm(-1j*wait*drift)
        group = []
        for j in range(5):
            cmd = theta*np.exp(-1j*(phase+j*step))*m/2
            drive = np.block([[np.zeros_like(m), cmd.conj().T], [cmd, np.zeros_like(m)]])
            group.append(free @ expm(-1j*(width*drift+drive)))
        gates.append(group)
    sig = 0.j
    for k in product(range(5), repeat=len(angles)):
        u = np.eye(2*n)
        for group, j in zip(gates, k, strict=True):
            u = group[j] @ u
        rho = u @ np.diag(s.populations) @ u.conj().T
        sig += np.exp(1j*step*np.dot(k, changes))*np.trace(m @ rho[:n, n:])
    return sig/5**len(angles)


def test_quadrupole_full_phase_cycles():
    site = hf.Nucleus(1., bench.GN[14], [[2., 1., 0.], [.5, 1., .6], [1., .2, 3.]],
                      hf.quadrupole(1., -3., .6))
    system = hf.from_tensors(.5, [site], g=[1.96, 2.1, 2.])
    s = end.Spectrometer(system, [.02, .03, .35], 9840., 4., microwave_axis=[1., .4, .2])
    scale = end.MUB_MHZ_T
    tau, a, b = .232, .37, .432
    phases = (.5, -.2, .13, .97)
    p = np.pi/2
    args = dict(calibration_mhz_t=scale)
    two = es.hahn(s, [tau, tau+.2], pi_us=.028, phases=phases[:2], **args)
    expected = _cycled(s, (p, 2*p), (.014, .028), phases[:2], (1, -2), (tau, tau), scale)
    assert_allclose(two.echo[0], expected, atol=1.e-13, rtol=0.)
    three = es.stimulated(s, a, tau_us=tau, pi2_us=.016, phases=phases[:3], **args)
    expected = _cycled(s, (p, p, p), (.016,)*3, phases[:3], (1, -1, -1), (tau, a, tau), scale)
    assert_allclose(three.echo[0], expected, atol=1.e-13, rtol=0.)
    four = es.hyscore(s, [0., a, b], [b, .1], tau_us=tau, pi2_us=.016,
                      mix_us=.04, phases=phases, **args)
    expected = _cycled(s, (p, p, 2*p, p), (.016, .016, .04, .016), phases,
                       (1, -1, 0, -1), (tau, a, b, tau), scale)
    assert four.echo.shape == (3, 2)
    assert_allclose(four.echo[1, 0], expected, atol=1.e-13, rtol=0.)
    # Three-pulse echoes and RF-off Mims use the same pulse train.
    m = s.mims(14., tau_us=tau, rf_us=a, rf_b1_t=0., pi2_us=.016)
    r = es.stimulated(s, a, tau_us=tau, pi2_us=.016)
    assert_allclose(r.echo, m.reference, atol=2.e-13, rtol=0.)


@pytest.mark.parametrize('idx,dt', [(0, .020), (1, .032)])
def test_semiquinone_15n_powder(idx, dt):
    trace = bench.semiquinone(bench.QB_RHOMBIC[idx], dt=dt)
    pos, height = bench.peak(trace)
    assert_allclose(pos, bench.QB_OBSERVED[idx], atol=.055)
    assert height > .001


def test_fixed_power_and_isotropic_powder():
    s = hf.from_tensors(.5, [hf.Nucleus(.5, bench.GN[1], 7.)], g=2.04)
    axis = end.Spectrometer(s, [0., 0., .34], 9700., 10.)
    args = dict(tau_us=[0., .1, .4], pi_us=.024, calibration_mhz_t=1.2*end.MUB_MHZ_T)
    powder = es.powder(s, .34, 9700., 10., es.hahn, order=5, azimuths=3, **args)
    fixed = es.hahn(axis, **args)
    assert_allclose(powder.echo, fixed.echo, atol=1.e-13, rtol=0.)
    assert_allclose(powder.reference, fixed.reference, atol=1.e-13, rtol=0.)
    assert abs(powder.reference-es.hahn(axis, 0., pi_us=.024).reference) > .0001


def _direct_system(r):
    """Build the projected SOC hyperfine operators without Pauli decomposition."""
    from electrolites.kramers import hyperfine_integrals, spin_operator

    nuclei = []
    for i, site in bench.ISOTOPES.items():
        pso, dip, fc = hyperfine_integrals(r.mol, i, r.active)
        field = dip+np.einsum('kl,pq->klpq', np.eye(3), fc)*(8*np.pi/3)
        unit = site.g_n*nist.ALPHA**2*.5*nist.E_MASS/nist.PROTON_MASS*nist.HARTREE2J/nist.PLANCK*1.e-6
        op = unit*(r.one_body(-1j*pso)+.5*nist.G_ELECTRON*r.transform(spin_operator(r, field)))
        nuclei.append(hf.Nucleus(.5, site.g_n, op[:, :2, :2]))
    return hf.from_states(aniso.SpinOrbitModel.from_qdpt(r).truncated(2), nuclei)


def test_cas_amidogen_doublet_and_gauge():
    r = bench.amidogen()
    s, trace = bench.radical(hf.from_kramers(r, bench.ISOTOPES))
    assert s.band_overlap > .999 and len(s.energies_mhz) == 16
    from electrolites.nuclear_isotopes import Isotope
    records = {i: Isotope(1 if i else 7, 1 if i else 15, site.spin, site.g_n)
               for i, site in bench.ISOTOPES.items()}
    _, canonical = bench.radical(hf.from_kramers(r, records))
    assert_allclose(canonical.echo, trace.echo, atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='does not match'):
        hf.from_kramers(r, {0: records[1]})
    with pytest.raises(ValueError, match='out of range'):
        hf.from_kramers(r, {3: records[1]})
    assert r.levels_cm[2] > 1.e4
    assert np.ptp(trace.normalized.real) > .1
    rng = np.random.default_rng(121)
    u = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
    other = r.vectors.copy()
    other[:, :2] = r.vectors[:, :2] @ u
    rev = dict(reversed(list(bench.ISOTOPES.items())))
    rotated = hf.from_kramers(replace(r, vectors=other), rev)
    # The pseudospin representation assumes a degenerate Kramers pair.
    # First retain the numerical splitting. Weyl's inequality bounds
    # the change in any gap by the doublet splitting after centering.
    split = r.levels_cm[1]*hf.MHZ_PER_CM
    raw, _ = bench.radical(_direct_system(r))
    assert_allclose(raw.energies_mhz, s.energies_mhz, atol=split+2.e-9, rtol=0.)
    # Impose the same zero-field degeneracy for a direct echo comparison.
    e = r.relative_energies.copy()
    e[:2] = 0.
    projected = _direct_system(replace(r, relative_energies=e))
    for sys in (projected, rotated):
        alt, check = bench.radical(sys)
        assert_allclose(alt.energies_mhz, s.energies_mhz, atol=2.e-9, rtol=0.)
        assert_allclose(check.echo, trace.echo, atol=2.e-12, rtol=0.)
    with pytest.raises(ValueError, match='isolated'):
        hf.from_kramers(r, bench.ISOTOPES, first=1)


def test_fft_sign_time_origin_and_scaling():
    t = .123+.01*np.arange(80)
    u = .07+.02*np.arange(40)
    x = (.1+.25j)*np.exp(-2j*np.pi*(-10.*t[:, None]+5.*u))
    trace = es.Trace((t, u), x, 1., 10.)
    for window in (None, 'hann', 'hamming'):
        spec = trace.spectrum(padding=2, window=window)
        i, j = np.unravel_index(abs(spec.amplitude).argmax(), spec.amplitude.shape)
        f, g = spec.frequency_mhz
        assert_allclose([f[i], g[j]], [-10., 5.])
        assert_allclose(spec.amplitude[i, j], .1+.25j, atol=1.e-13)
    ridges = es.Trace((t, u), (t[:, None]+1j*u), 1., 10.)
    assert_allclose(ridges.spectrum().amplitude, 0., atol=1.e-13)
    assert_array_equal(trace.echo, x)


def test_aliasing_and_invalid_inputs():
    s, *_ = bench.pair(4.)
    with pytest.raises(ValueError, match='Nyquist'):
        es.hahn(s, [.1, .2, .3]).spectrum()
    with pytest.raises(ValueError, match='uniformly'):
        es.hahn(s, [.1, .2, .23]).spectrum()
    for options in [dict(tau_us=-1.), dict(tau_us=[]), dict(tau_us=[0.], phases=[0.]),
                    dict(tau_us=[0.], pi_us=-1.), dict(tau_us=[0.], calibration_mhz_t=0.)]:
        with pytest.raises(ValueError):
            es.hahn(s, **options)
    for kwargs in [dict(padding=0), dict(window='other'), dict(padding=True)]:
        with pytest.raises(ValueError):
            es.hahn(s, [.01, .02, .03]).spectrum(**kwargs)
    with pytest.raises(ValueError, match='normalize'):
        _ = es.Trace(([0.],), np.ones(1), 0., 1.).normalized
    with pytest.raises(TypeError, match='Isotope'):
        hf.from_kramers(None, {1: (1., 2.)})
    for isotopes in ({}, {-1: hf.KramersSite(.5, 1.)}, {1: hf.KramersSite(.5, np.inf)}):
        with pytest.raises(ValueError):
            hf.from_kramers(None, isotopes)
