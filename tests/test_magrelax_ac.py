"""Driven susceptibility, finite-field equilibrium and independent dynamics."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c
from scipy.linalg import block_diag

from benchmarks.magrelax_ac import dense_response, driven_spin, random_model
from electrolites import aniso, magrelax as mr, somf

Z = np.array([0., 0., 1.])
X = np.array([1., 0., 0.])
Y = np.array([0., 1., 0.])
UNIT = aniso.MOLAR*aniso.MUB_CM
GPU = pytest.mark.skipif(not somf._have_gpu(), reason="needs a GPU")


def test_two_level_debye_amplitude_sign_and_units():
    t, delta, rate = 4., 2.1, 9.7
    p = mr.population([0., delta], [[0., rate], [0., 0.]], t)
    m = np.outer(Z, [-1., 2.])
    f0 = rate*(1+np.exp(-delta/(t*aniso.KB_CM)))/(2*np.pi)
    f = np.array([[0., f0], [10*f0, 1.e100]])
    out = mr.ac_susceptibility(p, f, moments=m)
    chi = out.project(2*Z)
    dc = UNIT/(t*aniso.KB_CM)*9*np.prod(p.equilibrium)
    expected = dc/(1+1j*(f/f0))
    assert out.susceptibility_cm3_mol.shape == (2, 2, 3, 3)
    assert_allclose(chi.susceptibility_cm3_mol, expected, atol=0., rtol=2.e-14)
    assert_allclose(chi.in_phase_cm3_mol[0], [dc, dc/2])
    assert_allclose(chi.loss_cm3_mol[0], [0., dc/2])
    assert_allclose(chi.phase_lag_rad, np.arctan(f/f0))
    assert np.isnan(out.project(X).phase_lag_rad).all()
    assert_allclose(out.project(Z, readout=-Z).susceptibility_cm3_mol, -expected)
    assert_allclose(out.isothermal_cm3_mol, out.static_cm3_mol)
    assert_allclose(out.adiabatic_cm3_mol, 0.)
    assert_allclose(out.blocked_cm3_mol, 0.)


def test_three_state_two_peaks():
    # Ho and Chibotaru, arXiv:1607.07576, Eqs. (1), (5)-(6).
    # Compare normalized dispersion and the relative spectral weights.
    t, ratio, r, u = 7., 200., .1, 1.
    e = [0., 0., aniso.KB_CM*t*np.log(ratio)]
    pop = mr.population(e, [[0., r, ratio*u], [0., 0., ratio*u], [0.]*3], t)
    moments = np.outer(Z, [1., -1., np.sqrt(.5*(1+2*ratio))])
    rates = [2*r+u, (1+2*ratio)*u]
    assert_allclose(pop.rates, rates)
    f = np.geomspace(1.e-3, 1.e4, 3001)
    ac = mr.ac_susceptibility(pop, f, moments=moments)
    chi = ac.project(Z).susceptibility_cm3_mol
    expected = (1/(1+2j*np.pi*f/rates[0]) + .5/(1+2j*np.pi*f/rates[1]))/1.5
    assert_allclose(chi/ac.static_cm3_mol[2, 2], expected, rtol=3.e-13)
    peaks = 1+np.flatnonzero(np.diff(np.sign(np.diff(-chi.imag))) < 0)
    assert_allclose(2*np.pi*f[peaks], rates, rtol=.02)


@pytest.mark.parametrize("barrier", [50., 700.])
def test_activated_rates_survive_frequency_scaling(barrier):
    p = mr.population([0., 0., barrier], [[0., 0., 1.], [0., 0., 1.], [0.]*3],
                      1./aniso.KB_CM)
    f = np.exp(-barrier)/(2*np.pi)
    ac = mr.ac_susceptibility(p, f, moments=np.outer(X, [1., -1., 0.]))
    assert_allclose(ac.project(X).susceptibility_cm3_mol, UNIT/(1+1j), rtol=5.e-13)
    assert ac.stationary_count == 1


def test_disconnected_components_and_constant_shifts():
    p = mr.population([0.]*4, [[0., 2., 0., 0.], [0.]*4, [0., 0., 0., 3.], [0.]*4],
                      1./aniso.KB_CM)
    m = np.array([[-1., -1., 1., 1.], [0., 0., -1., 1.], [1., 1., -2., 0.]])
    ac = mr.ac_susceptibility(p, [0., 12.], moments=m + 1.e12)
    assert ac.stationary_count == 2
    assert_allclose(ac.blocked_cm3_mol, UNIT*np.outer(X-Z, X-Z), atol=1.e-14)
    assert_allclose(ac.static_cm3_mol, .5*UNIT*np.outer(Y+Z, Y+Z), atol=1.e-14)
    assert_allclose(ac.isothermal_cm3_mol, UNIT*(m @ m.T)/4, atol=1.e-14)
    assert_allclose(ac.susceptibility_cm3_mol[0], ac.static_cm3_mol, atol=1.e-14)
    assert_allclose(ac.project(X).susceptibility_cm3_mol, 0., atol=1.e-28)


@pytest.mark.parametrize("e", [[0., 0., 5., 10.], [0., 1.e-13, 10.], [0., 3., 6., 9.]])
@pytest.mark.parametrize("grid", [None, mr.RamanGrid(.1, 58., 120)])
def test_density_matrix_resolvent_and_degenerate_rotations(e, grid):
    m = random_model(e, 319)
    args = dict(temperature=13., raman=grid, degenerate_cm=0.)
    q = m.secular(**args)
    hz = np.array([.6e10, 2.e10, 6.1e10, 1.e11, 2.e11])
    out = mr.ac_susceptibility(q, np.r_[0., hz])
    static, exact = dense_response(q, hz)
    assert_allclose(out.isothermal_cm3_mol, static, atol=1.e-14)
    assert_allclose(out.susceptibility_cm3_mol[1:], exact, atol=2.e-14, rtol=1.e-12)
    assert_allclose(out.susceptibility_cm3_mol[0], out.static_cm3_mol, atol=1.e-15)
    assert_allclose(out.susceptibility_cm3_mol[0].imag, 0.)
    # The loss functional is positive for arbitrary complex polarizations.
    chi = out.susceptibility_cm3_mol
    loss = (chi.conj().swapaxes(-1, -2)-chi)/(2j)
    assert np.linalg.eigvalsh(loss).min() > -1.e-15
    axis = np.array([2., -.3, .52])
    axis /= np.linalg.norm(axis)
    slow = q.magnetic_correlation(axis)
    assert_allclose(axis @ out.relaxing_cm3_mol @ axis,
                    slow.debye(out.hz)*UNIT/(aniso.KB_CM*q.temperature), atol=3.e-14)
    if e[0] == e[1]:
        u = block_diag([[1., 1j], [1j, 1.]]/np.sqrt(2.), np.eye(len(e)-2))
        rot = replace(m, moment=u.conj().T @ m.moment @ u,
                      coupling_cm=u.conj().T @ m.coupling_cm @ u)
        other = mr.ac_susceptibility(rot.secular(**args), out.hz)
        assert_allclose(chi, other.susceptibility_cm3_mol, rtol=2.e-12, atol=5.e-14)
        with pytest.raises(ValueError, match="degenerate"):
            mr.ac_susceptibility(m.rates(13., raman=grid), hz)


def test_adiabatic_window_full_high_frequency_and_time_reversal():
    s, t = aniso._spin(.5), 10.
    model = mr.SpinPhononModel([0., 0.], [3.1], [.0002*s[0]], aniso.GE*s)
    r, q = model.rates(t, field=Z), model.secular(t, field=Z)
    resonance = c*100*aniso.MUB_CM*aniso.GE
    hz = [0., r.gap_rate/(2*np.pi), resonance*1.e-4, resonance*.91, resonance*1.e12]
    out, pop = [mr.ac_susceptibility(obj, hz) for obj in (q, r)]
    expected = aniso.MOLAR*.5*aniso.GE*np.tanh(q.energies_cm[1]/(2*t*aniso.KB_CM))
    assert_allclose(out.adiabatic_cm3_mol, expected*np.diag([1., 1., 0.]), atol=1.e-15)
    assert_allclose(pop.adiabatic_cm3_mol, out.adiabatic_cm3_mol)
    assert_allclose(pop.relaxing_cm3_mol, out.relaxing_cm3_mol)
    assert_allclose(out.project().phase_lag_rad[1], np.pi/4)
    assert_allclose(out.project(X).in_phase_cm3_mol[2], expected, rtol=2.e-8)
    assert abs(out.project(X).susceptibility_cm3_mol[-1]) < 1.e-18
    assert np.linalg.norm(out.susceptibility_cm3_mol[-1]) < 1.e-12
    rev = mr.ac_susceptibility(model.secular(t, field=-Z), hz)
    assert_allclose(rev.susceptibility_cm3_mol, out.susceptibility_cm3_mol.swapaxes(-1, -2))
    assert abs(out.project(X, readout=Y).susceptibility_cm3_mol[3].imag) > .01


def test_pure_raman_dephasing_in_a_degenerate_pair():
    spin = aniso._spin(.5)
    model = mr.SpinPhononModel([0., 0.], [8., 17.], .02*spin[:2], spin)
    grid = mr.RamanGrid(.5, 60., 120)
    q = model.secular(10., raman=grid)
    hz = 1./(2*np.pi*q.correlation(spin[0]).integral_time)
    dc = UNIT/(4*aniso.KB_CM*10.)
    out = mr.ac_susceptibility(q, hz)
    assert out.stationary_count == 2
    assert_allclose(out.adiabatic_cm3_mol, 0.)
    assert_allclose(out.blocked_cm3_mol, dc*np.outer(Z, Z), atol=1.e-15)
    assert_allclose(out.susceptibility_cm3_mol, np.diag([dc, dc, 0.])/(1+1j), atol=1.e-15)
    assert_allclose(out.isothermal_cm3_mol, np.eye(3)*dc, atol=1.e-15)


def test_lossless_poles_and_disconnected_secular_solution():
    s = aniso._spin(.5)
    q = mr.SpinPhononModel([0., 3.], [4.], [np.zeros((2, 2))], s).secular(12.)
    resonance = c*100*3.
    out = mr.ac_susceptibility(q, [0., .9*resonance, 1.1*resonance])
    assert out.stationary_count == 2
    assert_allclose(out.static_cm3_mol, out.adiabatic_cm3_mol)
    assert out.blocked_cm3_mol[2, 2] > 0.
    assert_allclose(out.project(Z).susceptibility_cm3_mol, 0.)
    assert_allclose(out.project(X).in_phase_cm3_mol,
                    out.adiabatic_cm3_mol[0, 0]/(1-np.array([0., .9, 1.1])**2))
    with pytest.raises(ValueError, match="undamped"):
        mr.ac_susceptibility(q, resonance)
    # An exactly dark transition contributes zero even at its Bohr frequency.
    dark = replace(q, magnetic_moment=np.array([s[2]]*3))
    assert_allclose(mr.ac_susceptibility(dark, resonance).susceptibility_cm3_mol, 0.)


def test_independent_nonlinear_drive_and_fourier_demodulation():
    _, observed, linear = driven_spin(.001)
    _, half, _ = driven_spin(.0005)
    assert_allclose(half, linear, atol=7.e-8, rtol=0.)
    assert_allclose((4*half-observed)/3, linear, atol=5.e-10, rtol=0.)


def test_validation():
    q = random_model([0., 2.], 87).secular(4.)
    for hz in (True, -1., [0., -1.], np.inf, np.nan, [1.j], []):
        with pytest.raises(ValueError):
            mr.ac_susceptibility(q, hz)
    with pytest.raises(ValueError, match="device"):
        mr.ac_susceptibility(q, 0., device="other")
    with pytest.raises(ValueError, match="moment"):
        mr.ac_susceptibility(q, 0., moments=np.eye(2))
    with pytest.raises(ValueError, match="moment"):
        mr.ac_susceptibility(replace(q, magnetic_moment=None), 0.)
    with pytest.raises(ValueError, match="moment"):
        mr.ac_susceptibility(mr.rates([0., 1.], [2.], [np.eye(2)], 4.), 0.)
    p = mr.population([0., 1.], [[0., 2.], [0., 0.]], 10.)
    for m in (None, np.eye(2), np.full((3, 2), 1j), np.full((3, 2), np.nan)):
        with pytest.raises(ValueError):
            mr.ac_susceptibility(p, 10., moments=m)
    with pytest.raises(TypeError, match="expected"):
        mr.ac_susceptibility([], 1.)
    for direction in (None, [0.]*3, [0.], np.full(3, np.inf)):
        with pytest.raises(ValueError):
            mr.ac_susceptibility(q, 1.).project(direction)


@GPU
def test_a100_modes_quadrature_and_batched_sweeps():
    m = random_model([0., 0., 3., 6., 9., 9.], 731)
    grid = mr.RamanGrid(.1, 90., 180)
    hz = np.r_[0., np.geomspace(1.e-5, 1.e14, 51199)].reshape(200, 256)
    for method, b in ((m.secular, 0.*Z), (m.rates, Z)):
        cpu = method(10., raman=grid, field=b)
        gpu = method(10., raman=replace(grid, backend="gpu"), field=b)
        ref = mr.ac_susceptibility(cpu, hz)
        for data in (cpu, gpu):
            other = mr.ac_susceptibility(data, hz, device="gpu")
            assert other.device == "gpu"
            assert_allclose(other.susceptibility_cm3_mol, ref.susceptibility_cm3_mol,
                            rtol=5.e-11, atol=5.e-13)


def test_low_temperature_van_vleck_and_narrow_resonance():
    # Vanishing excited population still gives a virtual response. Probe
    # the neighboring floating-point frequencies of a very narrow line.
    gap, t = 2., .0001
    m = mr.SpinPhononModel([0., gap], [gap], [1.e-8*aniso._spin(.5)[0]], aniso._spin(.5))
    q = m.secular(t)
    assert q.equilibrium[1] == 0.
    center = c*100*gap
    hz = np.array([np.nextafter(center, 0.), center, np.nextafter(center, np.inf)])
    out = mr.ac_susceptibility(q, hz)
    static = .5*UNIT/gap
    assert_allclose(out.adiabatic_cm3_mol, static*np.diag([1., 1., 0.]))
    gamma = .5*m.rates(t).gap_rate
    expected = sum((gamma+2j*np.pi*pole)/(gamma+2j*np.pi*(pole+hz))
                   for pole in [-center, center])
    assert_allclose(out.project(X).susceptibility_cm3_mol, .5*static*expected, rtol=4.e-15)
    assert out.project(X).loss_cm3_mol.argmax() == 1


def test_molecular_ac_and_direct_finite_fields():
    from benchmarks.magrelax import FIELD
    from benchmarks.magrelax_ac import electronic

    m = electronic("O2", "cpu")
    t, b = 20., np.asarray(FIELD)
    options = dict(field=b, shape="damped", min_gap=.001)
    q, r = m.secular(t, **options), m.rates(t, **options)
    response = mr.ac_susceptibility(q, [0., 1., 200.])
    pop = mr.ac_susceptibility(r, response.hz)
    assert_allclose(response.relaxing_cm3_mol, pop.relaxing_cm3_mol, atol=1.e-14)
    assert_allclose(response.adiabatic_cm3_mol, pop.adiabatic_cm3_mol, atol=1.e-14)

    def magnetization(field):
        h = np.diag(m.energies_cm) + aniso.MUB_CM*np.einsum("a,aij->ij", field, m.moment)
        e, v = np.linalg.eigh(h)
        p = np.exp(-e/(aniso.KB_CM*t))
        z = v.conj().T @ m.moment @ v
        return -aniso.MOLAR*(z.diagonal(axis1=1, axis2=2).real @ (p/p.sum()))

    step = .0002
    finite = [(magnetization(b+d)-magnetization(b-d))/(2*step) for d in step*np.eye(3)]
    assert response.stationary_count == 1
    assert_allclose(response.static_cm3_mol, np.array(finite).T, atol=4.e-12, rtol=2.e-10)
    assert np.all(response.project().loss_cm3_mol[1:] > 0.)


def test_integrated_loss_and_static_mixing():
    from scipy.integrate import simpson

    model = random_model([0., 2., 5.], 819)
    model = replace(model, coupling_cm=5*model.coupling_cm)
    hz = np.geomspace(1.e-4, 1.e26, 16385)
    for obj in (model.secular(20.), model.rates(20.)):
        out = mr.ac_susceptibility(obj, hz)
        integral = 2/np.pi*simpson(-out.susceptibility_cm3_mol.imag, x=np.log(hz), axis=0)
        high = out.adiabatic_cm3_mol if out.method == "population" else 0.
        assert_allclose(integral, out.static_cm3_mol-high, atol=2.e-14, rtol=0.)


def test_periodic_rates_with_field_dependent_vertices():
    from benchmarks.magrelax_ac import driven_populations

    m = random_model([0., 3., 7.], 39)
    d = np.broadcast_to(m.moment, (4, 3, 3, 3)).copy()*.03
    m = replace(m, moment_derivative=d)
    r = m.rates(12., field=[.15, -.21, .44], shape="damped", raman=mr.RamanGrid(0., 56., 90))
    hz = r.gap_rate/(2*np.pi)
    axis = r.field/np.linalg.norm(r.field)
    exact = mr.ac_susceptibility(r, hz).susceptibility_cm3_mol @ axis
    large, small = [driven_populations(m, r, hz, h) for h in (.001, .0005)]
    assert_allclose((4*small-large)/3, exact, atol=2.e-10, rtol=0.)
