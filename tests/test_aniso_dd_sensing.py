"""Signed filters, high harmonics, phase cycling and independent time evolution."""
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from benchmarks.aniso_dd_sensing import harmonics, nv
from benchmarks.aniso_odmr import RATES, X, Z, triplet
from electrolites.aniso_dd_sensing import Magnetometer, Train, _secular
from electrolites.aniso_odmr import ODMR
from electrolites.aniso_pulsed_odmr import Pulse, PulsedODMR


@pytest.mark.parametrize('word', ['Y', 'YY', 'XYX', 'XYXYYXYX'])
def test_filter_direct_integration(word):
    tr = Train(word, .31)
    gap = .73
    for f in (0., .21, .5/(gap+.31), 1.5/(gap+.31), 12.003):
        phase, t = 0., 0.
        phi = 1.23
        for j in range(len(word)+1):
            dt = gap/2 if j in (0, len(word)) else gap
            phase += (-1)**j*quad(lambda x: np.cos(2*np.pi*f*x+phi), t, t+dt)[0]
            t += dt+.31
        val = tr.phase(gap, f, .2, phi, 2.3)
        assert val[0] == pytest.approx(2*np.pi*.2*2.3*phase, abs=1.e-12)
    assert tr.response(0., .73)[0] == 0.
    assert tr.response(gap, 0.)[0] == 0.


def test_signed_carr_purcell_harmonics():
    f, w = .5, .124
    k = np.arange(4)
    # Supplementary Eq. 2 gives the envelope. A fixed cosine phase
    # reverses the sign at each successive odd resonance.
    gap = (2*k+1)/(2*f)-w
    gamma = 2*np.pi*28030.
    b = 1.e-6
    for n in (2, 8, 40):
        tr = Train.cpmg(n, w)
        expected = 2*gamma*b*n/(2*np.pi*f)*np.cos(np.pi*f*w)*(-1)**k
        np.testing.assert_allclose(tr.phase(gap, f, b, 0., 28030.), expected, atol=1.e-13)
    expected = -4*gamma*b/(2*np.pi*f)*np.cos(.5*np.pi*f*w)**2
    tr = Train.cpmg(1, w)
    np.testing.assert_allclose(tr.phase((2*k+1)/f-w, f, b, np.pi/2, 28030.), expected)
    assert tr.ideal(.4)[0] == pytest.approx(np.sin(.4))
    assert tr.ideal(.4, readout='X')[0] == pytest.approx(-np.cos(.4))


def test_carrier_plus_ac_against_direct_schrodinger():
    # A small energy scale allows converged direct laboratory integration.
    model = ODMR(triplet(2.3), triplet(.7), RATES, .41/28025.*Z)
    study = PulsedODMR(model, 7., (.03, .25), initial=np.diag([0., 1., 0.]))
    f0, mw, pi, gap = 1.89, 1.71/28025., .35, .94
    f, field, phi = .53, .27/28025., .33
    h = np.diag([2.71, 0., 1.89])
    probe = np.diag([1., 0., -1.])*.27
    x = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])*1.71/np.sqrt(2.)

    def solve(y, time, dt, angle=None, ac=True):
        def rhs(t, v):
            ham = h
            if angle is not None:
                ham = ham+x*np.cos(2*np.pi*f0*t+angle)
            if ac:
                ham = ham+probe*np.cos(2*np.pi*f*(t-pi/2)+phi)
            return -2j*np.pi*(ham @ v)

        return solve_ivp(rhs, [time, time+dt], y, method='DOP853',
                         rtol=1.e-12, atol=1.e-13).y[:, -1]

    y = solve(np.array([0., 1., 0.], complex), 0., pi/2, 0., False)
    t = pi/2
    for dt, axis in [(gap/2, None), (pi, 0.), (gap, None), (pi, -np.pi/2), (gap/2, None)]:
        y = solve(y, t, dt, axis)
        t += dt
    ref = np.outer(y, y.conj())
    photo = []
    for factor in (1., 3.):
        z = solve(y, t, factor*pi/2, -np.pi/2, False)
        photo.append(np.vdot(z, study.gate @ z).real)
    m = Magnetometer(study, f0, mw, pi)
    err = []
    for splits in (8, 16, 32, 64, 128):
        out = m.run(Train('XY', pi), gap, f, field, phi,
                    splits_per_pi=splits, steps_per_cycle=128)
        err.append(np.max(abs(ref-out.before_readout[0])))
    assert max(np.array(err[1:])/err[:-1]) < .27
    assert err[-1] < 2.e-5
    np.testing.assert_allclose([out.photons[0], out.opposite[0]], photo, atol=2.e-5)
    assert out.omitted_ratio[0] == 0.


def test_zero_field_matches_full_clock_with_nucleus():
    from benchmarks.aniso_odmr import nv as system

    model = system(.003*Z, hyperfine=True)
    study = PulsedODMR(model, 20., (0., .25))
    f, b, pi = 2786., .00013, .17
    tr = Train('XY', .37)
    gap = np.array([0., .1, .37, 1., 2.7])
    m = Magnetometer(study, f, b, pi)
    out = m.run(tr, gap, .5, 0., dephasing_per_us=.2, three_half=False, batch_size=2)
    p = [Pulse(pi/2, b), Pulse(.37, b), Pulse(.37, b, -np.pi/2)]
    for angle, observed in [(-np.pi/2, out.photons), (np.pi/2, out.opposite)]:
        ref = study.run(f, [*p, Pulse(pi/2, b, angle)], [gap/2, gap, gap/2],
                        dephasing_per_us=.2)
        np.testing.assert_allclose(ref.photons, observed, rtol=0., atol=2.e-9)
    np.testing.assert_allclose(out.sensing_us, 2*(gap+.37))


def test_degenerate_secular_blocks_and_resonant_rejection():
    h = np.diag([.1, .1, 2.])
    op = np.array([[0., 1j, .3], [-1j, 0., .4], [.3, .4, .5]])
    e, slopes, u, _ = _secular(h, op)
    np.testing.assert_allclose(u @ np.diag(e) @ u.conj().T, h, atol=1.e-13)
    np.testing.assert_allclose(slopes, [-1., 1., .5])
    block = op.copy()
    block[:2, 2] = block[2, :2] = 0.
    np.testing.assert_allclose(u @ np.diag(slopes) @ u.conj().T, block, atol=1.e-13)
    q = np.linalg.qr(np.random.default_rng(12).normal(size=(3, 3)))[0]
    _, _, rotated, _ = _secular(q @ h @ q.T, q @ op @ q.T)
    result = rotated @ np.diag(slopes) @ rotated.conj().T
    np.testing.assert_allclose(result, q @ block @ q.T, atol=2.e-13)
    model = ODMR(triplet(2.), triplet(.7), RATES, 0.*Z)
    s = PulsedODMR(model, 1., (0., .2))
    m = Magnetometer(s, 2., 1.e-5, .1, ac_axis=X)
    with pytest.raises(ValueError, match='resonant'):
        m.run(Train('Y', .1), .3, 2., 1.e-6)
    z = m.run(Train('Y', .1), .3, 1., 1.e-6)
    assert z.omitted_ratio[0] > .01
    with pytest.raises(ValueError):
        Magnetometer(s, 2., 1.e-5, .1, ac_operator_mhz_t=1j*np.eye(3))


def test_xy8_shift_and_anomalous_harmonics():
    tr = Train.xy8(5, .126)
    tau = np.linspace(2.25, 2.5, 1001)
    f = tr.ideal(tr.phase(tau, .2, 45.6e-9, np.deg2rad(181.2), 28030.))
    x = tau[f.argmax()]
    assert 500/(x+.126) == pytest.approx(200., abs=.03)
    assert 500/x == pytest.approx(210.6, abs=.05)
    data = harmonics('cpu', splits=16).reshape(3, 3, 2)
    assert data[:, :, 0].max() < .012
    np.testing.assert_allclose(data[:, :, 1], [[0., 0., 0.], [1., 0., 0.], [.71, .27, 0.]],
                               atol=.012)


def test_inputs():
    for word, width in [('', .1), ('XQ', .2), ('X', -.1)]:
        with pytest.raises(ValueError):
            Train(word, width)
    m = nv(.124)
    tr = Train.xy8(1, .124)
    for kwargs in [dict(backend='a'), dict(batch_size=0), dict(preparation='A'),
                   dict(readout='B'), dict(steps_per_cycle=3), dict(splits_per_pi=0)]:
        with pytest.raises(ValueError):
            m.run(tr, [0., .1], .3, 0., **kwargs)
    for bad in [-1., np.nan, 1.e12, [[1.]]]:
        with pytest.raises(ValueError):
            m.run(tr, bad, .1, 1.e-6)
    with pytest.raises(ValueError):
        m.run(Train.cpmg(2), .1, .1, 1.e-6)
    with pytest.raises(ValueError):
        tr.phase([.1, .2], [.1, .2, .3], 1.e-6, 0., 28030.)


def test_signed_lab_resonances():
    from benchmarks.aniso_dd_sensing import signed_resonances

    _, phase, signal = signed_resonances('cpu')
    np.testing.assert_array_equal(np.sign(phase), [1., -1., 1., -1.])
    np.testing.assert_allclose(signal, -.162786*np.sin(phase), atol=1.e-3)
