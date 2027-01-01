"""Independent quadrature, exact two-spin and phase-cycle checks for DEER."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.constants import h, mu_0, physical_constants
from scipy.integrate import solve_ivp
from scipy.special import erf, roots_legendre
from scipy.spatial.transform import Rotation

from benchmarks import aniso_deer as bench
from benchmarks.aniso_deer import X, Y, Z, OFFSETS
from electrolites import aniso, aniso_deer as deer
from electrolites.aniso_endor import MUB_MHZ_T

B = .345
FREQ = B*MUB_MHZ_T*aniso.GE+np.array(OFFSETS)


def test_fresnel_and_si_units():
    mu = physical_constants['Bohr magneton'][0]
    f = mu_0/(4*np.pi)*(aniso.GE*mu)**2/h*1.e21
    assert_allclose(deer.D_MHZ_NM3, f, rtol=2.e-7)
    r = np.array([1.83, 2.859, 6.])
    t = np.array([0., -1.e-9, .033, -.045, .51, 1.8])
    x, w = roots_legendre(320)
    direct = np.cos(2*np.pi*t[:, None, None]*(1.-3*x*x)*deer.D_MHZ_NM3/r[:, None]**3) @ (w/2.)
    assert_allclose(deer.kernel(t, r), direct, atol=1.e-12)
    assert_allclose(deer.kernel(t, r), deer.kernel(-t, r), atol=1.e-15)


def test_single_peak_complex_fit_vs_direct_angle_and_distance_average():
    x, w = roots_legendre(144)
    t = np.linspace(-.17, 1.6, 187)
    dt = t-.022
    a, d, depth, k = 1.3-2.1j, 2.72, .358, .18
    for sigma in [0., .092]:
        y, wy = roots_legendre(89)
        p = np.exp(-.5*(5*y)**2)*wy
        f = deer.D_MHZ_NM3*(1.-3*x*x)/(d+sigma*5*y[:, None])**3
        echo = (np.cos(2*np.pi*dt[:, None, None]*f) @ (.5*w)) @ (p/p.sum())
        data = a*np.exp(-k*abs(dt))*(1-depth+depth*echo)
        fit = deer.fit_ruler(t, data, distance_nm=2.65, width_nm=sigma*.7)
        assert_allclose([fit.distance_nm, fit.width_nm, fit.depth, fit.decay_per_us, fit.refocus_us],
                        [d, sigma, depth, k, .022], atol=1.e-8)
        assert_allclose(fit.amplitude, a, atol=1.e-9)
        assert_allclose(fit.predicted, data, atol=1.e-9)
        assert fit.relative_rms < 1.e-9


def test_packet_sign_units_magic_angle_and_exchange():
    ex = .15
    pair = bench.ruler(exchange=ex/deer.MHZ_PER_CM)
    for n in [X, Z, np.sqrt(2./3)*X+Z/np.sqrt(3)]:
        p = pair.packet(B*n, Y, offsets_mhz=OFFSETS)
        assert_allclose(p.frequencies_mhz, FREQ)
        assert_allclose(p.transition_mu_b, aniso.GE/2.)
        assert_allclose(p.coupling_mhz, deer.D_MHZ_NM3/8.*(1.-3*n[2]**2)-ex, atol=1.e-13)
        assert p.mixing_ratio < .05


def test_ideal_single_crystal_modulation_and_flip_probability():
    t = np.linspace(-.51, 1.04, 79)
    for axis in [Z, X]:
        phase = 2*np.pi*deer.D_MHZ_NM3/8.*(1.-3*axis[2]**2)*t
        for angle in [0., .81, np.pi/2, np.pi]:
            exp = deer.Experiment(*FREQ, .6, 1.1, 7., pump=deer.Pulse(angle))
            echo = exp.crystal(bench.ruler(), t, B*axis, Y, offsets_mhz=OFFSETS)
            assert_allclose(echo.normalized.real, 1.-np.sin(angle/2)**2*(1.-np.cos(phase)),
                            atol=1.e-12)
    assert echo.max_leakage == 0.


def test_ideal_powder_and_convergence():
    t = np.linspace(-.15, .15, 27)
    exp = deer.Experiment(*FREQ, .6, 1.1, 500.)
    target = deer.kernel(t, 2.)[:, 0]
    low = exp.powder(bench.ruler(), t, B, offsets_mhz=OFFSETS, order=9, rolls=1)
    high = exp.powder(bench.ruler(), t, B, offsets_mhz=OFFSETS, order=47, rolls=1)
    assert np.max(abs(low.normalized.real-target)) > .05
    assert_allclose(high.normalized.real, target, atol=1.e-7)


def independent_cycle(packet, experiment, t):
    # Explicitly generate all coherence orders of the two-spin density
    # operator, applying the phase weights only after receiver detection.
    a = np.array([np.kron(v, np.eye(2)) for v in aniso._spin(.5)])
    b = np.array([np.kron(np.eye(2), v) for v in aniso._spin(.5)])
    fa, fb = packet.frequencies_mhz
    h0 = fa*a[2]+fb*b[2]+packet.coupling_mhz*a[2] @ b[2]
    p = np.exp(-np.diag(h0)/(aniso.KB_CM*deer.MHZ_PER_CM*experiment.temperature))
    initial = np.diag(p/p.sum())
    ca, cb = experiment.carriers
    drift = h0-ca*a[2]-cb*b[2]
    phases = np.arange(5)*(2*np.pi/5)

    def pulses(pulse, spin, moment):
        tau = pulse.duration_us
        scale = 2*moment/pulse.reference_g
        width = pulse.fwhm_us
        rad = 2*np.sqrt(np.log(2))/width
        area = np.sqrt(np.pi)/rad*erf(tau*rad/2)
        out = []
        for phase in phases:
            drive = pulse.angle*scale*(np.cos(phase)*spin[0]+np.sin(phase)*spin[1])/area

            def rhs(x, vec):
                h = 2*np.pi*drift+np.exp(-(x*rad)**2)*drive
                return (-1j*h @ vec.reshape(4, 4)).ravel()

            solution = solve_ivp(rhs, (-tau/2, tau/2), np.eye(4, dtype=complex).ravel(),
                                 method='DOP853', rtol=1.e-11, atol=1.e-13)
            assert solution.success
            out.append(solution.y[:, -1].reshape(4, 4))
        return out

    def free(length):
        return np.diag(np.exp(-2j*np.pi*np.diag(drift)*length))

    ma, mb = packet.transition_mu_b
    u, v, w = (pulses(experiment.first, a, ma), pulses(experiment.refocus, a, ma),
               pulses(experiment.pump, b, mb))
    t1, t2 = experiment.tau1, experiment.tau2
    d = experiment.first.duration_us
    assert d == experiment.refocus.duration_us == experiment.pump.duration_us
    f1, f2, f3, f4 = free(t1-d), free(t1+t-d), free(t2-t-d), free(t2-d/2)
    echo = 0.j
    for i, j, k, last in product(range(5), repeat=4):
        total = f4 @ v[last] @ f3 @ w[k] @ f2 @ v[j] @ f1 @ u[i]
        out = total @ initial @ total.conj().T
        signal = 1j*ma*np.trace((a[0]-1j*a[1]) @ out)
        echo += np.exp(1j*(phases[i]-2*phases[j]+2*phases[last]))*signal
    return echo/(5**4)


def test_gaussian_pulses_vs_dop853_and_625_step_phase_cycle():
    t = .147
    pair = bench.ruler()
    packet = pair.packet(B*Z, X, offsets_mhz=OFFSETS)
    carriers = FREQ+[-4.1, 10.3]
    ref = independent_cycle(packet, bench.shaped(carriers), t)
    errors = []
    for steps in [8, 16, 32, 64]:
        exp = bench.shaped(carriers, steps=steps)
        echo = exp.crystal(pair, t, B*Z, X, offsets_mhz=OFFSETS)
        errors.append(abs(echo.signal[0]-ref)/abs(ref))
    assert max(np.array(errors[1:])/errors[:-1]) < .08
    assert errors[-1] < 2.e-7


def test_pair_gauge_rotation_and_diagonal_exact_hamiltonian():
    m = aniso._spin(.5)
    g = np.array([[2.001, .003, -.004], [.001, 2.006, 0.], [.005, -.007, 2.01]])
    a = np.einsum('ab,bij->aij', g, m)
    model = aniso.SpinOrbitModel([0., 0.], m, a-aniso.GE*m)
    x = m[[2, 0, 1]]
    ca = aniso.Center(model, 2, -15*Z, exchange=x)
    cb = aniso.Center(model, 2, 36*Y)
    j = np.array([[1., .3, -.1], [0., 1.2, .05], [.2, -.5, .8]])/deer.MHZ_PER_CM
    pair = deer.Pair(ca, cb, exchange=j)
    p = pair.packet(B*Z, X, offsets_mhz=OFFSETS)
    direction = g.T @ Z
    direction /= np.linalg.norm(direction)
    ax = direction[[2, 0, 1]]
    zeeman = g @ direction
    expected = (zeeman @ pair.dipole @ zeeman-ax @ j @ direction)*deer.MHZ_PER_CM
    assert_allclose(p.coupling_mhz, expected, atol=1.e-13)
    assert_allclose(p.frequencies_mhz, B*MUB_MHZ_T*np.linalg.norm(g.T @ Z)+OFFSETS)
    assert_allclose(p.transition_mu_b, np.linalg.norm(np.cross(g.T @ X, direction))/2)
    u = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2.)
    clone = aniso.SpinOrbitModel([0., 0.], u.conj().T @ m @ u, u.conj().T @ model.orbital @ u)
    cc = aniso.Center(clone, 2, ca.position, exchange=u.conj().T @ x @ u)
    r = Rotation.from_rotvec([.54, -.31, .26]).as_matrix()
    other = deer.Pair(cc.rotated(r), cb.rotated(r), exchange=r @ j @ r.T)
    pp = other.packet(B*r @ Z, r @ X, offsets_mhz=OFFSETS)
    assert_allclose(p.coupling_mhz, pp.coupling_mhz)
    assert_allclose(p.mixing_ratio, pp.mixing_ratio)
    assert_allclose(p.frequencies_mhz, pp.frequencies_mhz)
    assert_allclose(p.transition_mu_b, pp.transition_mu_b)
    exp = bench.shaped(p.frequencies_mhz)
    t = [-.2, .53]
    echo = exp.crystal(pair, t, B*Z, X, offsets_mhz=OFFSETS)
    r_echo = exp.crystal(other, t, B*r @ Z, r @ X, offsets_mhz=OFFSETS)
    assert_allclose(echo.normalized, r_echo.normalized, atol=1.e-10)


def test_molecular_orientation_and_complex_powder_average():
    pair = bench.molecular()
    packet = pair.packet(B*Z, X, offsets_mhz=OFFSETS)
    assert_allclose(packet.coupling_mhz, -4.79394805, atol=5.e-6)
    exp = bench.shaped(packet.frequencies_mhz)
    t = [0., .1, .4]
    echo = exp.crystal(pair, t, B*Z, X, offsets_mhz=OFFSETS)
    other = exp.crystal(pair, t, B*X, Y, offsets_mhz=OFFSETS)
    assert abs(echo.reference) > 10*abs(other.reference)
    powder = exp.powder(pair, t, B, offsets_mhz=OFFSETS, order=35, rolls=2)
    assert_allclose(powder.normalized.real, [.99548943, .39616391, .18265473], atol=3.e-6)
    assert powder.max_mixing < .007
    assert powder.max_leakage < 2.e-5
    # Six field directions with one roll. Average before normalization.
    low = exp.powder(pair, t, B, offsets_mhz=OFFSETS, order=3, rolls=1)
    frames = [exp.crystal(pair, t, B*v, w, offsets_mhz=OFFSETS)
              for v, w in [(X, Z), (-X, Z), (Y, Z), (-Y, Z), (Z, Y), (-Z, Y)]]
    combined = sum(e.signal for e in frames)/sum(e.reference for e in frames)
    assert_allclose(low.normalized, combined, atol=1.e-11)
    assert np.max(abs(combined-np.mean([e.normalized for e in frames], axis=0))) > .1


def test_weak_coupling_breakdown_and_rectangular_leakage():
    # At identical frequencies |+-> and |-+> mix maximally. The exact
    # splitting survives even when the secular diagonal is degenerate.
    pair = bench.ruler()
    same = pair.packet(B*Z, X)
    assert same.mixing_ratio > 1.e8
    s = aniso._spin(.5)
    h = sum(np.kron(s[i], s[i])*c for i, c in enumerate([1., 1., -2.]))
    exact = np.linalg.eigvalsh(h[1:3, 1:3]*deer.D_MHZ_NM3/8.)
    assert_allclose(np.diff(exact), [deer.D_MHZ_NM3/8.])
    with pytest.raises(ValueError, match='weak coupling'):
        bench.shaped(FREQ).crystal(pair, .1, B*Z, X)
    # A hard rectangular pulse can invert both packets. The assigned-spin
    # approximation then has poor selectivity despite small static mixing.
    broad = deer.Experiment(*FREQ, .8, 2., 50., pump=deer.Pulse(np.pi, .001))
    out = broad.crystal(pair, .1, B*Z, X, offsets_mhz=OFFSETS)
    assert out.max_leakage > .85
    assert out.max_mixing < .05


def test_invalid_inputs_and_dead_time(tmp_path):
    m = bench.spin_only(.5)
    c = aniso.Center(m, 2, Z)
    with pytest.raises(ValueError):
        deer.Pair(c, c)
    broken = aniso.SpinOrbitModel([0., 1.], m.spin, m.orbital)
    with pytest.raises(ValueError, match='degenerate'):
        deer.Pair(c, aniso.Center(broken, 2, Y))
    with pytest.raises(ValueError):
        deer.kernel(0., -1.)
    for y in [np.zeros(9), np.ones(7), [np.nan]*9]:
        with pytest.raises(ValueError):
            deer.fit_ruler(np.arange(9), y, distance_nm=2.)
    with pytest.raises(ValueError):
        deer.Pulse(np.pi, .01, .0001)
    with pytest.raises(ValueError):
        deer.Experiment(1., 1., 1., 1., 1.)
    exp = bench.shaped(FREQ)
    for axis in [Z*0, Z]:
        with pytest.raises(ValueError):
            exp.crystal(bench.ruler(), .1, B*Z, axis)
    for delay in [-.78, 1.98]:
        with pytest.raises(ValueError, match='overlap'):
            exp.crystal(bench.ruler(), delay, B*Z, X, offsets_mhz=OFFSETS)
    with pytest.raises(ValueError):
        exp.powder(bench.ruler(), .1, B, rolls=0)
    f = tmp_path/'changed.DTA'
    f.write_bytes(b'incorrect')
    with pytest.raises(ValueError, match='Fig. 4a'):
        bench.teucher_trace(f)
