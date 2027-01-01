"""Independent optical rate equations, direct time propagation and spin tests."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from benchmarks.aniso_odmr import RATES, X, Y, Z, nv, resonances, triplet
from electrolites import aniso_hyperfine_epr as hf
from electrolites.aniso_odmr import ODMR, Rates, Triplet


def _rates(r, k):
    a = np.zeros((7, 7))
    for i in range(3):
        a[i, i+3] = r.radiative
        a[i+3, i] = k
        a[6, i+3] = r.isc_zero if i == 1 else r.isc_one
        a[i, 6] = r.return_zero if i == 1 else r.return_one
    return a


def _diag(result):
    return np.r_[result.ground.diagonal(), result.excited.diagonal(), result.shelf.diagonal()]


def test_population_and_yield():
    model = nv(.001*Z)
    r = RATES
    # At stationarity all seven populations follow by balancing each ISC branch.
    k = 7.
    isc = np.array([r.isc_one, r.isc_zero, r.isc_one])
    excited = np.array([r.return_one, r.return_zero, r.return_one])/isc
    p = np.r_[excited*(r.radiative+isc)/k, excited, 1.]
    p /= p.sum()
    steady = model.steady(k)
    np.testing.assert_allclose(_diag(steady), p)
    assert steady.emission_per_us == pytest.approx(r.radiative*sum(p[3:6]))
    np.testing.assert_allclose(model.sweep([2850., 2860.], 0., Y, pump_per_us=k).contrast, 0.,
                               atol=1.e-14)


@pytest.mark.parametrize('prob', [.05, .5, 1.])
def test_delta_train_rate_equations(prob):
    # Allow unfinished decays at the arrival of the next pulse.
    r = RATES
    t = np.linspace(0., .019, 13)
    result = nv(0.*Z).pulsed(t, period_us=t[-1], excitation_probability=prob)
    dark = _rates(r, 0.)
    pulse = np.eye(7)
    pulse[:3, :3] *= 1-prob
    pulse[3:6, :3] = prob*np.eye(3)
    step = expm(t[-1]*(dark-np.diag(dark.sum(0)))) @ pulse
    e, v = np.linalg.eig(step)
    p = v[:, np.argmin(abs(1.-e))].real
    p /= p.sum()
    np.testing.assert_allclose(_diag(result.before), p, atol=1.e-13)
    amp = r.radiative*(pulse @ p)[3:6]
    decay = dark.sum(0)[3:6]
    np.testing.assert_allclose(result.emission_per_us, np.exp(-np.outer(t, decay)) @ amp)
    expected = amp @ ((1.-np.exp(-t[-1]*decay))/decay)
    assert result.photons_per_cycle == pytest.approx(expected, rel=1.e-12)
    assert result.emission_per_us[-1] == pytest.approx(result.before.emission_per_us)


def test_periodic_harmonics_against_lab_time():
    # Artificial low MHz scale to resolve counter-rotating effects. Propagate
    # the entire 7-by-7 density by its time-domain master equation, no blocks.
    r = Rates(3., .4, 2.2, 1., .6)
    pump, d, de, mw, freq, detuning = 1.9, 1.2, .95, .59, 1.1, .16
    model = ODMR(triplet(d), triplet(de), r, Z*detuning/28025.)
    h0 = np.diag([d+detuning, 0., d-detuning, de+detuning, 0., de-detuning, 0.])
    drive = np.zeros((7, 7), complex)
    drive[:3, :3] = mw/np.sqrt(2)*np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]])
    w = _rates(r, pump)
    loss = .5*(w.sum(0)[:, None]+w.sum(0))

    def rhs(t, z):
        rho = z[:-1].reshape(7, 7)
        h = h0+drive*np.cos(2*np.pi*freq*t)
        drho = -2j*np.pi*(h @ rho-rho @ h)-loss*rho+np.diag(w @ rho.diagonal())
        return np.r_[drho.ravel(), r.radiative*rho.diagonal()[3:6].sum()]

    initial = np.r_[np.eye(7, dtype=complex).ravel()/7, 0.]
    solution = solve_ivp(rhs, (0., 52./freq), initial, t_eval=np.arange(50., 53.)/freq,
                         method='DOP853', atol=1.e-12, rtol=2.e-11)
    assert solution.success
    averages = freq*np.diff(solution.y[-1].real)
    assert abs(np.diff(averages)[0]) < 1.e-9
    values = [model.sweep(freq, mw/28025., Y, pump_per_us=pump, order=k)
              for k in (1, 3, 6, 10)]
    err = [abs(v.emission_per_us[0]-averages[-1]) for v in values]
    leak = [v.omitted_drive_per_us[0] for v in values]
    assert err[0] > 1.e-4 and err[0] > err[1] > err[2] and err[-1] < 1.e-9
    assert np.all(np.diff(leak) < 0.) and leak[-1] < 1.e-7


def test_no_spin_contrast_without_spin_selective_loss():
    model = nv(.002*(X+Y), rates=Rates(37., 12., 12., 1., .5))
    out = model.sweep([2820., 2870., 2920.], .0001, X, pump_per_us=1.2)
    np.testing.assert_allclose(out.contrast, 0., atol=1.e-11)


def test_nitrogen_triplet():
    # Compare microwave positions to a separate static hyperfine Hamiltonian.
    q = [0., 0., -4.96]
    from electrolites.aniso_nuclear_bath import MU_N_MHZ_T
    site = hf.Nucleus(1., 3.077/MU_N_MHZ_T, [-2.70, -2.70, -2.14], q)
    f = resonances(triplet(nuclei=(site,)), .001)
    assert len(f) == 6
    model = nv(.001*Z, hyperfine=True, dephasing=.5)
    probe = (f[:, None]+np.array([-.05, 0., .05])).ravel()
    out = model.sweep(probe, 2.e-6, X, pump_per_us=.5)
    assert np.all(out.contrast.reshape(6, 3).argmax(1) == 1)
    assert np.min(out.contrast) > .001
    assert out.omitted_drive_per_us.max() < 1.e-5


def test_optical_and_spin_covariance():
    def run(rot):
        def transform(a):
            return rot @ np.asarray(a) @ rot.T

        a = transform([[3., -.7, .1], [0., 2., .1], [.1, .3, 1.]])
        site = hf.Nucleus(.5, -.567, a)
        g = transform([[2., 0., .01], [0., 2.1, .02], [.01, 0., 2.01]])
        ground = Triplet(transform(np.diag([.001, .002, .1])), g, (site,))
        excited = Triplet(transform(np.diag([0., 0., .04])), g, (site,))
        model = ODMR(ground, excited, RATES, rot @ (1.e-3*(Z+.7*X)), optical_axis=rot @ Z,
                     dephasing_per_us=.53, nuclear_reset_per_us=.3)
        p = model.pulsed([0., .013], period_us=.11, excitation_probability=.2)
        out = model.sweep(np.linspace(2915., 2990., 19), 3.e-5, rot @ (X+Y), pump_per_us=5.)
        return np.r_[p.emission_per_us, p.photons_per_cycle, out.contrast, out.reference_per_us]

    rotation = Rotation.from_rotvec([.7, -1.2, .1]).as_matrix()
    np.testing.assert_allclose(run(np.eye(3)), run(rotation), atol=2.e-10, rtol=1.e-10)


def test_disconnected_and_bad_inputs():
    with pytest.raises(ValueError):
        Rates(1., 2., 3., 0., 0.)
    with pytest.raises(ValueError):
        Rates(-1., 2., 3., 1., 1.)
    half = hf.Nucleus(.5, 1., [0., 0., .25])
    level = triplet(nuclei=(half,))
    with pytest.raises(ValueError, match='same ordered'):
        ODMR(level, triplet(), RATES, Z)
    with pytest.raises(ValueError):
        ODMR(level, level, RATES, Z, max_nuclear_states=1)
    m = ODMR(level, level, RATES, Z)
    with pytest.raises(ValueError, match='disconnected'):
        m.steady(5.)
    with pytest.raises(ValueError, match='disconnected'):
        m.pulsed(.02, period_us=.1, excitation_probability=.2)
    m = nv(0.*Z)
    for k in (0., -1., np.inf, 1j):
        with pytest.raises(ValueError):
            m.steady(k)
    for prob, t in [(-.1, .03), (1.1, .09), (.4, -.02), (.2, .101)]:
        with pytest.raises(ValueError):
            m.pulsed(t, period_us=.1, excitation_probability=prob)
    for opt in [dict(backend='a'), dict(batch_size=0), dict(order=False), dict(order=1.5)]:
        with pytest.raises(ValueError):
            m.sweep(1., 1., Z, pump_per_us=1., **opt)
    for f, p, axis in [(0., 0., Z), (1., -.1, Y), (1., .1, Z*0.)]:
        with pytest.raises(ValueError):
            m.sweep(f, p, axis, pump_per_us=1.)
