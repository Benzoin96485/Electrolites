"""Analytical exchange, independent density propagation and reset tests."""
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from benchmarks.aniso_hartmann_hahn import BARE, FIELD, NOMINAL, london, vector
from benchmarks.aniso_odmr import ODMR, RATES, Triplet, Z, hf
from electrolites.aniso_hartmann_hahn import HartmannHahn, OpticalReset


X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
W = np.diag([1., -1.])
ID = np.eye(2)


def test_transverse_gap_entanglement_and_swap():
    # A perpendicular to the mean nuclear Hamiltonian leaves two disjoint
    # two-state problems. Both can be solved without electron truncation error.
    a = vector(.36, 90.)
    model = london(a)
    pair, = model.crossings()
    assert pair.gap_mhz == pytest.approx(.18)
    f = np.sqrt(BARE**2-.18**2)
    assert pair.frequency_mhz == pytest.approx(f)
    mean = BARE*Z+.5*a
    initial = .5*(ID+(mean[0]*X+mean[2]*W)/f)
    out = model.run([.25/.18, .5/.18], f, initial=initial)
    np.testing.assert_allclose(out.bright[:, 0], [.5, 1.], atol=1.e-11)
    np.testing.assert_allclose(out.after.density[0], .5*ID, atol=1.e-11)
    np.testing.assert_allclose(out.after.density[1], ID-initial, atol=1.e-11)
    # Infinite-temperature initial state includes the counter-rotating pair.
    t = np.linspace(0., 25., 83)
    for rate in (f, f-.05):
        expected = 0.
        for sign in (-1., 1.):
            w = np.hypot(.18, rate+sign*f)
            expected += .5*(.18/w*np.sin(np.pi*w*t))**2
        result = model.run(t, rate)
        np.testing.assert_allclose(result.bright[:, 0], expected, atol=2.e-10)


def test_published_conventions_and_ordering():
    a = london(vector(.44, 56.))
    b = london(vector(.88, 56.))
    assert a.crossings()[0].frequency_mhz == pytest.approx(5.88013409)
    assert b.crossings()[0].frequency_mhz == pytest.approx(5.99448276)
    assert a.crossings()[0].gap_mhz == pytest.approx(.18238827)
    assert b.crossings()[0].gap_mhz == pytest.approx(.36477653)
    forward = a.run(2.66, NOMINAL, sequence='+', cycles=[1, 2, 10, 10**6])
    backward = a.run(2.66, NOMINAL, sequence='-', cycles=[1, 2, 10, 10**6])
    np.testing.assert_allclose(forward.after.polarization, -backward.after.polarization,
                               atol=1.e-10)
    assert forward.bright[0, 0] > .49 and forward.bright[-1, 0] < .001
    alt = a.run(2.66, NOMINAL, sequence='+-', cycles=500)
    reverse = a.run(2.66, NOMINAL, sequence='-+', cycles=500)
    assert np.min(alt.bright) > .99
    assert alt.after.polarization[0] > .99 and reverse.after.polarization[0] < -.99
    erased = a.run(2.66, NOMINAL, sequence='++-', cycles=100, retention=0.)
    np.testing.assert_allclose(erased.bright, forward.bright[0, 0])
    np.testing.assert_allclose(erased.after.density[0], .5*ID, atol=1.e-12)


@pytest.mark.parametrize('pulse', [None, 12.7])
def test_direct_ket_space_reset_and_photon_readout(pulse):
    a = np.array([.38, -.21, .27])
    model = london(a, readout=True)
    state = .5*(ID+.24*X-.38*Y+.60*W)
    seq = '+--'
    out = model.run(1.43, 5.93, sequence=seq, cycles=5, initial=state,
                    detuning_mhz=.14, pulse_mhz=pulse, retention=.93, wait_us=.37)
    h0 = -.5*BARE*W
    h1 = h0-.5*(a[0]*X+a[1]*Y+a[2]*W)
    static = np.block([[h0, 0.*ID], [0.*ID, h1+.14*ID]])
    hold = expm(-2j*np.pi*1.43*(static+.5*5.93*np.kron(X, ID)))
    free = expm(-2j*np.pi*.37*h0)
    for _ in range(5):
        before = state
        shots, photons = [], []
        for label in seq:
            n = 1 if label == '+' else 3
            if pulse is None:
                rot = expm(-1j*n*np.pi/4*np.kron(Y, ID))
            else:
                rot = expm(-2j*np.pi*.25*n/pulse*(static+.5*pulse*np.kron(Y, ID)))
            u = rot @ hold @ rot
            joint = u @ np.kron(np.diag([1., 0.]), state) @ u.conj().T
            shots.append(np.trace(joint[:2, :2]).real)
            photons.append(np.trace(model._gate[0] @ joint[:2, :2]+model._gate[1] @ joint[2:, 2:]).real)
            reduced = joint[:2, :2]+joint[2:, 2:]
            state = .93*free @ reduced @ free.conj().T+.07*.5*ID
    np.testing.assert_allclose(out.before.density[0], before, atol=3.e-10)
    np.testing.assert_allclose(out.after.density[0], state, atol=3.e-10)
    np.testing.assert_allclose(out.bright[0], shots, atol=3.e-10)
    np.testing.assert_allclose(out.photons[0], photons, atol=3.e-10)


@pytest.mark.parametrize('interaction', [0., .44])
def test_finite_reset_against_whole_optical_cycle(interaction):
    # No lock interval. The two ideal Y rotations put the electron in -1.
    # Keep independent nuclear phases in both optical manifolds.
    a = interaction*np.array([[.7, 0., .9], [.5, -.3, 0.], [.2, -.6, 1.]])
    gs = Triplet([0., 0., 30./hf.MHZ_PER_CM], nuclei=(hf.Nucleus(.5, 1., a),))
    es = Triplet([0., 0., 20./hf.MHZ_PER_CM], nuclei=(hf.Nucleus(.5, 1., -a.T),))
    field = .001*Z
    om = ODMR(gs, es, RATES, field, nuclear_reset_per_us=.08)
    gate = (.03, .25)
    contact = OpticalReset(om, 11., gate, .35, .41)
    state = .5*(ID+.4*X+.3*Y+.5*W)
    result = HartmannHahn(gs, field, readout=contact).run(0., 1., initial=state)
    start = np.zeros_like(om._trace, dtype=complex)
    start[om._blocks[0]] = np.kron(np.diag([0., 0., 1.]), state).ravel()
    laser = om._dark+11.*om._pump
    final = om._state(expm(om._dark*.41) @ expm(laser*.35) @ start)
    reduced = np.trace((final.ground+final.excited).reshape(3, 2, 3, 2), axis1=0, axis2=2)
    photons = quad(lambda t: (om._light @ expm(t*laser) @ start).real, *gate)[0]
    np.testing.assert_allclose(result.after.density[0], reduced+final.shelf, atol=1.e-11)
    assert result.photons.item() == pytest.approx(photons, abs=1.e-11)
    assert result.reset_bright.item() == pytest.approx(np.trace(final.ground[2:4, 2:4]), abs=1.e-11)
    if not interaction:
        expected = .5*np.exp(-.08*(.35+.41))
        assert result.after.polarization.item() == pytest.approx(expected, abs=1.e-11)
    with pytest.raises(ValueError, match='beyond'):
        HartmannHahn(gs, field, readout=OpticalReset(om, 11., gate, .2, .41))


@pytest.mark.parametrize('field,label,sign', [(.00045, '+', 1), (.002, '-', -1)])
def test_lab_cosine_clock_against_direct_ode(field, label, sign):
    a = np.array([[.7, 0., .9], [.5, -.3, 0.], [.2, -.6, 1.]])
    gs = Triplet([0., 0., 30./hf.MHZ_PER_CM], nuclei=(hf.Nucleus(.5, 1., a),))
    om = ODMR(gs, gs, RATES, field*Z)
    study = HartmannHahn(gs, field*Z)
    assert study.branch_sign == sign
    out = study.run(.127, 2.3, detuning_mhz=.24, pulse_mhz=4.7, sequence=label,
                    lab_steps=256)
    # Integrate every physical carrier cycle on one absolute time axis.
    pulse = (.25 if label == '+' else .75)/4.7
    carrier = study.carrier_mhz-sign*.24
    y = -.5*np.pi*sign
    start = 0.
    initial = np.kron(np.array([[0.], [1.], [0.]]), ID)
    wave = initial.astype(complex).ravel()
    for length, rate, phase in [(pulse, 4.7, y), (.127, 2.3, 0.), (pulse, 4.7, y)]:
        def rhs(t, v):
            peak = rate/study.rabi_mhz_t*np.cos(2*np.pi*carrier*t+phase)
            h = om._ground_mhz+om._drive[0]*peak
            return (-2j*np.pi*h @ v.reshape(6, 2)).ravel()

        sol = solve_ivp(rhs, [start, start+length], wave, method='DOP853',
                        rtol=1.e-12, atol=1.e-13)
        assert sol.success
        start += length
        wave = sol.y[:, -1]
    ket = wave.reshape(6, 2)
    joint = .5*ket @ ket.conj().T
    expected = np.trace(joint.reshape(3, 2, 3, 2), axis1=0, axis2=2)
    np.testing.assert_allclose(out.after.density[0], expected, atol=1.e-8, rtol=0.)
    assert out.bright.item() == pytest.approx(np.trace(joint[2:4, 2:4]), abs=1.e-8)
    assert out.spectator.item() == pytest.approx(np.trace(joint[:2, :2]), abs=1.e-8)


def test_covariance_spin_one_quadrupole_and_batching():
    d = np.diag([0., 0., 2870./hf.MHZ_PER_CM])
    g = np.diag([2.002, 2.003, 2.005])
    a = np.array([[.1, .2, 0.], [0., -.4, .5], [.2, -.15, .1]])
    q = hf.quadrupole(1., .25, .42)
    r = Rotation.from_rotvec([.3, .4, -.7]).as_matrix()
    out = []
    for rotation, batch in [(np.eye(3), 1), (r, 20)]:
        d1, g1, a1, q1 = [rotation @ tensor @ rotation.T for tensor in (d, g, a, q)]
        site = hf.Nucleus(1., .41, a1, q1)
        model = HartmannHahn(Triplet(d1, g1, (site,)), FIELD*rotation[:, 2],
                             optical_axis=rotation[:, 2], polarization=rotation[:, 0])
        assert len(model.crossings()) == 3
        out.append(model.run(np.linspace(0., 2., 15), 1.65, sequence='+-', cycles=3,
                             batch_size=batch))
    np.testing.assert_allclose(out[0].bright, out[1].bright, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(out[0].after.vector @ r.T, out[1].after.vector,
                               rtol=0., atol=1.e-9)


def test_uncoupled_and_rejections():
    model = london(np.zeros(3))
    out = model.run(np.linspace(0., 20., 21), BARE)
    assert np.max(out.bright) < 1.e-13
    assert model.crossings()[0].gap_mhz == 0.
    assert out.photons is None
    for kwargs in [dict(retention=1.01), dict(wait_us=-1.), dict(sequence=''), dict(sequence='X'),
                   dict(cycles=0), dict(cycles=True), dict(cycles=1.4), dict(cycles=[]),
                   dict(batch_size=0), dict(backend='nonexistent'), dict(pulse_mhz=0.),
                   dict(lab_steps=3), dict(lab_steps=32, detuning_mhz=-1.e6),
                   dict(initial=ID), dict(initial=np.diag([-.2, 1.2]))]:
        with pytest.raises(ValueError):
            model.run(.1, 1., **kwargs)
    with pytest.raises(ValueError):
        HartmannHahn(Triplet([0., 0., 1.]), Z)
    for kwargs in [dict(branch=0), dict(branch=False), dict(polarization=Z)]:
        with pytest.raises(ValueError):
            HartmannHahn(Triplet([0., 0., 1.], nuclei=(hf.Nucleus(.5, 1., 0.),)), .01*Z, **kwargs)
    with pytest.raises(ValueError, match='degenerate'):
        london(np.zeros(3), bare=0.).crossings()
