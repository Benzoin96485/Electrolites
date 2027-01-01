"""Phase-coherent pulse timing, optical readout and direct dynamics."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from benchmarks.aniso_odmr import X, Y, Z, RATES, nv, triplet
from electrolites.aniso_odmr import ODMR
from electrolites.aniso_pulsed_odmr import Pulse, PulsedODMR


def _diagonal_model(r):
    a = np.zeros((7, 7))
    for i in range(3):
        a[i, i+3] = RATES.radiative
        a[i+3, i] = r
        a[6, i+3] = RATES.isc_zero if i == 1 else RATES.isc_one
        a[i, 6] = RATES.return_zero if i == 1 else RATES.return_one
    return a-np.diag(a.sum(axis=0))


def test_prepare_and_delayed_gate():
    # Independent classical optical kinetics along the symmetry axis.
    study = PulsedODMR(nv(.001*Z), 17., [.03, .23], wait_us=.12, readout_per_us=29.)
    a = _diagonal_model(17.)
    v = np.linalg.lstsq(np.vstack([a, np.ones(7)]), np.r_[np.zeros(7), 1.], rcond=None)[0]
    p = (expm(.12*_diagonal_model(0.)) @ v)[:3]
    assert study.ground_probability == pytest.approx(p.sum())
    np.testing.assert_allclose(study.initial, np.diag(p/p.sum()), atol=1.e-12)
    b = _diagonal_model(29.)
    for i in range(3):
        sol = solve_ivp(lambda t, x: np.r_[b @ x[:7], RATES.radiative*x[3:6].sum()],
                        [0., .23], np.eye(8)[i], t_eval=[.03, .23], rtol=1.e-11, atol=1.e-13)
        count = sol.y[-1, 1]-sol.y[-1, 0]
        assert study.gate[i, i] == pytest.approx(count, abs=1.e-10)


def test_phase_clock_against_lab_frame():
    # Very strong drive at low frequency. Both noncommutation and the global
    # phase accumulated during the delay materially affect the readout.
    f = 1.59
    field = Z*.29/28025.
    model = ODMR(triplet(1.9), triplet(.7), RATES, field)
    study = PulsedODMR(model, 1.7, [.02, .41], initial=np.diag([0., 1., 0.]))
    pulses = [Pulse(1.53, .47/28025., .31, X), Pulse(1.01, .51/28025., -.27, Y)]
    intervals = np.array([0., .25, 1.034, 5.2])
    reference = []
    for wait in intervals:
        y = np.array([0., 1., 0.], complex)
        start = 0.
        for i, p in enumerate(pulses):
            h0 = np.diag([1.9+.29, 0., 1.9-.29])
            drive = np.array([[0, 1., 0], [1., 0, 1.], [0, 1., 0]])/np.sqrt(2.)
            if i:
                drive = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]])/np.sqrt(2.)

            def rhs(t, x):
                amp = 28025.*p.peak_t*np.cos(2*np.pi*f*t+p.phase_rad)
                return -2j*np.pi*((h0+amp*drive) @ x)

            end = start+p.duration_us
            y = solve_ivp(rhs, (start, end), y, method='DOP853',
                          rtol=1.e-12, atol=1.e-13).y[:, -1]
            if i == 0:
                y *= np.exp(-2j*np.pi*h0.diagonal()*wait)
            start = end+wait
        reference.append(np.vdot(y, study.gate @ y).real)
    errors = []
    for steps in [8, 16, 32, 64, 128]:
        out = study.run(f, pulses, [intervals], steps_per_cycle=steps)
        errors.append(max(abs(out.photons-reference)))
    assert np.all(np.array(errors[1:]) < .1*np.array(errors[:-1]))
    assert errors[-1] < 1.e-8
    np.testing.assert_allclose(out.duration_us, 1.53+1.01+intervals)


def test_split_pulse_and_vector_timing():
    s = PulsedODMR(nv(.003*Z, hyperfine=True), 20., [0., .25])
    lengths = np.linspace(.0, .1, 18)
    f = 2786.0
    p = Pulse(lengths, .0003, .37, [1., 2., 0.])
    one = s.run(f, [p])
    half = Pulse(lengths/2., .0003, .37, [1., 2., 0.])
    two = s.run(f, [half, half], [0.], batch_size=5)
    np.testing.assert_allclose(one.photons, two.photons, atol=2.e-11, rtol=0.)
    assert abs(one.contrast[0]) < 1.e-13 and max(one.contrast) > .15
    weak = s.run(f, [Pulse(.02, 0.)])
    assert abs(weak.contrast[0]) < 1.e-6


def test_ramsey_echo_and_dephasing():
    # A resolved branch, nearly ideal pulses and a carrier at exact resonance.
    s = PulsedODMR(nv(.01*Z), 10., [0., .23])
    f = 2870.-.01*28025.
    peak = 1.*np.sqrt(2)/28025.
    a, b = Pulse(.25, peak), Pulse(.5, peak)
    delays = np.arange(5)*.25
    bright = s.run(f, [a, a], [delays])
    echo = s.run(f, [a, b, a], [delays, delays])
    assert np.max(abs(echo.contrast)) < 1.e-4
    assert bright.contrast.min() > .2
    r = s.run(f, [a, a], [delays], dephasing_per_us=2.)
    np.testing.assert_allclose(r.contrast/bright.contrast, .5*(1.+np.exp(-2.*delays)),
                               atol=1.e-4, rtol=0.)
    reverse = s.run(f, [a, Pulse(.25, peak, np.pi)], [delays])
    assert np.max(abs(reverse.contrast)) < 1.e-4


def test_inputs():
    model = nv(.001*Z)
    for gate in ([0., 0.], [-.01, .02], [.1, 0.], [1.]):
        with pytest.raises(ValueError):
            PulsedODMR(model, 1., gate)
    for bad in (np.eye(3), np.eye(2)/2., np.diag([1., .1, -.1]), 1j*np.eye(3)):
        with pytest.raises(ValueError):
            PulsedODMR(model, 1., [0., .2], initial=bad)
    s = PulsedODMR(model, 1., [0., .2])
    p = Pulse(.1, .0002)
    for pulses, delays in [([], []), ([p], [.1]), ([p, p], [-.1]), ([Pulse(-1., .1)], []),
                           ([Pulse(1., .1, 0., Z*0.)], []), ([Pulse(1.e9, .1)], [])]:
        with pytest.raises(ValueError):
            s.run(2810., pulses, delays)
    for kwargs in [dict(backend=None), dict(steps_per_cycle=0), dict(batch_size=1.2),
                   dict(dephasing_per_us=-1.)]:
        with pytest.raises(ValueError):
            s.run(2810., [p], [], **kwargs)


def test_envelope_units_and_raw_revival(tmp_path):
    from zipfile import ZipFile
    from benchmarks.aniso_pulsed_odmr import archive, envelope, revival

    dest = tmp_path/'experiment.zip'
    with ZipFile(dest, 'w') as z:
        for kind, end, scale, lifetime in [('Ramsey', 5., 1000., 2.1), ('Spinecho', 198., 1., 530.)]:
            t = np.linspace(0., end, 100)
            y = .03+.8*np.exp(-(t/lifetime)**1.3)
            rows = ['tau [ns],Data,Fit,Envelope']
            for x, v in zip(t, y, strict=True):
                rows.append(f'{x*scale},{np.cos(2*np.pi*x/40.)},0.,{v}')
            z.writestr(f'Data/Spin coherence/No Hole Region/NV2/day_{kind}_2.781_GHz.txt',
                       '\n'.join(rows))
    scans = archive(dest)['NH', 2]
    for key, target in [('ramsey', 2.1), ('echo', 530.)]:
        np.testing.assert_allclose(envelope(scans[key]), [target, 1.3], atol=1.e-6)
    assert abs(revival(scans['echo'])-40.) < .2


def test_serial_carbon_revivals():
    from benchmarks.aniso_pulsed_odmr import carbon
    data = carbon('cpu')
    errors = np.max(abs(data[1:]-data[0]), axis=1)
    assert np.all(np.diff(errors) < 0.)
    assert errors[-1] < .015
    assert min(data[-1]) < -.09
    np.testing.assert_allclose(data[-1, ::100], 1., atol=.002)
