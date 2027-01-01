"""Finite phonon reservoirs, detailed balance and V15 literature arithmetic."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq

from benchmarks import magrelax_phonon_bottleneck as bench
from electrolites import aniso, magrelax as mr


def _network():
    e = [0., .8, 1.6]
    t = 3.
    d = mr.population(e, [[0., 7., 3.], [0., 0., 4.], [0., 0., 0.]], t)
    aux = mr.population(e, [[0., 0., .8], [0., 0., .6], [0., 0., 0.]], t)
    return mr.PhononBottleneck(d, [.42, .7], [1.2, 2.3], bypass=aux), d, aux


def test_shared_gap_and_independent_nonlinear_dynamics():
    b, direct, aux = _network()
    assert_array_equal(b.packet_cm, [.8, 1.6])
    assert_array_equal(b.packet, [0, 1, 0])
    assert_allclose(b.spontaneous, direct.generator[b.lower, b.upper]
                    - direct.generator[b.upper, b.lower])
    p = np.array([.2, .5, .3])
    x = np.array([.3, 1.8])
    times = np.r_[0., np.geomspace(.001, 4., 100)]
    r = b.run(times, populations=p, occupations=x)

    def rhs(_, y):
        a, z = y[:3], y[3:5]
        rd = direct.generator
        v = aux.generator @ a
        leak = (b.equilibrium_n-z)*[1.2, 2.3]
        heat = b.energies_cm @ v+np.dot([.42*.8, .7*1.6], leak)
        for low, high, k, count in [(0, 1, 0, .42), (1, 2, 0, .42), (0, 2, 1, .7)]:
            flux = (rd[low, high]-rd[high, low])*((1+z[k])*a[high]-z[k]*a[low])
            v[low] += flux
            v[high] -= flux
            leak[k] += flux/count
        return np.r_[v, leak, heat]

    ref = solve_ivp(rhs, [0., 4.], np.r_[p, x, 0.], method='DOP853', t_eval=times,
                    rtol=1.e-12, atol=1.e-14)
    assert ref.success
    assert_allclose(r.populations, ref.y[:3].T, atol=2.e-10, rtol=0.)
    assert_allclose(r.occupations, ref.y[3:5].T, atol=2.e-10, rtol=0.)
    assert_allclose(r.heat_cm, ref.y[5], atol=2.e-10, rtol=0.)
    assert_allclose(r.first_law_error_cm, 0., atol=1.e-12)
    assert np.min(np.diff(r.entropy_production_kb)) >= -1.e-10
    y = np.r_[p-b.equilibrium, x-b.equilibrium_n, 0.]
    h = 1.e-5
    grad = [(rhs(0., np.r_[p, x, 0.]+v)-rhs(0., np.r_[p, x, 0.]-v))/(2*h)
            for v in h*np.eye(6)]
    assert_allclose(b._jac(0., y).toarray(), np.array(grad).T, atol=2.e-10)


def test_closed_bath_final_temperature_and_plateau():
    gap, t, count = 2., 4., .35
    d = mr.population([0., gap], [[0., 50.], [0., 0.]], t)
    b = mr.PhononBottleneck(d, count, 0.)
    trace = b.run([0., .01, .1, 1.], populations=[.8, .2])
    total = .2+count/np.expm1(gap/(aniso.KB_CM*t))

    def residual(beta):
        return 1./(np.exp(beta)+1.)+count/np.expm1(beta)-total

    u = brentq(residual, .1, 10.)
    assert gap/(aniso.KB_CM*u) < t
    assert_allclose(trace.populations[-1, 1], 1./(1+np.exp(u)), atol=2.e-12)
    assert_allclose(trace.occupations[-1, 0], 1./np.expm1(u), atol=2.e-12)
    assert_array_equal(trace.heat_cm, 0.)
    assert_allclose(trace.first_law_error_cm, 0., atol=1.e-13)
    assert trace.entropy_production_kb[-1] > 0.
    modes = b.linearized()
    assert modes.stationary_count == 2 and modes.gap_rate == 0.
    ratio = np.tanh(gap/(2*aniso.KB_CM*t))**2/count
    corr = modes.correlation([1., -1.])
    assert_allclose(corr.plateau/corr.variance, ratio/(1+ratio), atol=1.e-13)
    assert np.isinf(corr.integral_time)


def test_fast_escape_recovers_fixed_bath():
    d = mr.population([0., 1.], [[0., 30.], [0., 0.]], 3.)
    b = mr.PhononBottleneck(d, .1, 1.e10)
    p = np.array([.1, .9])
    times = np.linspace(0., .1, 9)
    r = b.run(times, populations=p)
    ref = np.array([expm(d.generator*t) @ p for t in times])
    assert_allclose(r.populations, ref, atol=5.e-9, rtol=0.)
    assert_allclose(b.linearized().gap_rate, d.gap_rate, rtol=2.e-8)


def test_disconnected_classes_and_absent_direct_edges():
    d = mr.population([0., 1., 2.], [[0., 0., 2.], [0., 0., 0.], [0., 0., 0.]], 5.)
    b = mr.PhononBottleneck(d, .02, 1.)
    r = b.run([0., 1., 5.], populations=[.06, .92, .02])
    assert_allclose(r.populations[:, 1], .92, atol=1.e-14)
    modes = b.linearized()
    assert modes.stationary_count == 2
    x = modes.correlation([0., 1., 0.])
    assert_allclose(x.plateau, x.variance)
    with pytest.raises(ValueError, match='direct spin'):
        mr.PhononBottleneck(mr.population([0., 1.], np.zeros((2, 2)), 4.), .1, 0.)


def test_thermal_stationarity_and_linear_response():
    b, direct, aux = _network()
    r = b.run([0., 1., 1.e3])
    assert_array_equal(r.populations, np.tile(direct.equilibrium, (3, 1)))
    assert_array_equal(r.occupations, np.tile(b.equilibrium_n, (3, 1)))
    assert_array_equal(r.heat_cm, 0.)
    assert_allclose(r.entropy_production_kb, 0., atol=1.e-14)
    jac = b._jac(0., np.zeros(6)).toarray()[:-1, :-1]
    assert_allclose(jac[:3, :3], direct.generator+aux.generator)
    slow = b.linearized()
    rates = np.sort(-np.linalg.eigvals(jac).real)
    assert_allclose(rates[1:], slow.rates, rtol=2.e-13)
    values = np.array([.5, -.7, 1.])
    corr = slow.correlation(values)
    p = direct.equilibrium
    eps = .0001
    dp = p*(values-p @ values)*eps
    times = np.linspace(0., 3., 50)
    pos = b.run(times, populations=p+dp, atol=1.e-14)
    neg = b.run(times, populations=p-dp, atol=1.e-14)
    assert_allclose((pos.populations-neg.populations) @ values/(2*eps), corr.at(times), atol=1.e-9)


def test_acoustic_modes_and_nonoverlap():
    gaps, width = np.array([1., 2.5]), .2
    speeds = np.array([1500., 1600., 2500.])
    count = mr.acoustic_mode_count(gaps, 200., speeds, width)
    # Independent volume in reciprocal space for each polarization.
    def sphere(gap):
        k = 2*np.pi*100*c*gap/speeds
        return 4*np.pi/3*np.sum(k**3)*200.e-30/(2*np.pi)**3

    expected = [sphere(x+width/2)-sphere(x-width/2) for x in gaps]
    assert_allclose(count, expected, rtol=2.e-14)
    assert_allclose(mr.acoustic_mode_count(gaps, 200., 2500., width),
                    mr.acoustic_mode_count(gaps, 200., [2500.]*3, width))
    for bad in [[1., 1.01], [1., .5], [.05]]:
        with pytest.raises(ValueError, match='windows'):
            mr.acoustic_mode_count(bad, 200., 2000., .2)


def test_v15_strong_limit_and_nonlinear_law():
    finite, exact = bench.v15()
    assert_allclose(finite, exact, rtol=1.e-9)
    reported_model = bench.recovery_time(bench.TEMPERATURES, bench.FIELDS[:, None])
    assert_allclose(finite-reported_model, .010001, atol=1.e-6)
    err = []
    for b in (100., 1000.):
        trace, x, ref = bench.implicit(b)
        assert_allclose(trace.first_law_error_cm, 0., atol=2.e-13)
        err.append(max(abs(x-ref)))
    assert err[1] < .11*err[0] and err[1] < .00018


def test_v15_published_equation_and_rounding():
    paper = bench.PAPER_THEORY
    y = bench.recovery_time(bench.TEMPERATURES, bench.FIELDS[:, None])
    assert_allclose(y, [[8797.57, 1375.14], [6073.83, 1295.72]], atol=.01)
    assert abs(y[1, 0]-paper[1, 0]) > .6*paper[1, 0]
    for times in paper:
        gap, alpha = bench.invert(times)
        assert_allclose(alpha*(np.tanh(gap/(2*bench.TEMPERATURES))/gap)**2, times)
    lo, hi = bench.rounded_intervals()
    assert hi[0] < .08 and hi[3] < lo[1] < 130.
    assert 2.91 < lo[5] < hi[5] < 2.93
    a, b = bench.alpha_ratio_bounds()
    assert 1.159 < a < b < 1.183


@pytest.mark.parametrize('raman', [False, True])
def test_projected_ferric_chloride(raman):
    r, bath, trace = bench.iron(raman)
    assert len(bath.packet_cm) == 15
    assert_allclose(trace.first_law_error_cm, 0., atol=1.e-11)
    assert np.min(np.diff(trace.entropy_production_kb)) > -2.e-11
    assert_allclose(trace.populations[-1], bath.equilibrium, atol=1.e-12)
    assert_allclose(trace.occupations[-1], bath.equilibrium_n, atol=1.e-10)
    assert_allclose(trace.moment_mu_b, trace.populations @ r.magnetic_moments.T)
    assert trace.moment_mu_b[0, 2] < 0. < trace.moment_mu_b[-1, 2]
    corr = bath.linearized().correlation(r.magnetic_moments[2])
    assert corr.integral_time > r.magnetic_correlation([0., 0., 1.]).integral_time
    assert_allclose(corr.integral_time, .00011296543 if raman else .00011363242, rtol=2.e-7)


def test_invalid_inputs_and_thermal_underflow():
    b, d, _ = _network()
    for count, gamma in [(.01, -.2), (0., 1.), ([1.], 1.), (.01, np.inf)]:
        with pytest.raises(ValueError):
            mr.PhononBottleneck(d, count, gamma)
    for kw in [dict(populations=[1., 0., .1]), dict(occupations=[-.1, .1]),
               dict(populations=[.7, -.2, .5]), dict(atol=0.)]:
        with pytest.raises(ValueError):
            b.run([0., 1.], **kw)
    for grid in [[.01, .1], [0., 0.], [0., .1, .05]]:
        with pytest.raises(ValueError):
            b.run(grid)
    with pytest.raises(MemoryError):
        b.linearized(memory_mb=1.e-6)
    degenerate = mr.population([0., 0., 2.], np.zeros((3, 3)), 2.)
    with pytest.raises(ValueError, match='nondegenerate'):
        mr.PhononBottleneck(degenerate, 1., 1.)
    cold = mr.population([0., 1.], [[0., 1.], [0., 0.]], .001)
    with pytest.raises(ValueError, match='bypass'):
        mr.PhononBottleneck(d, 1., 1., bypass=cold)
    frozen = mr.PhononBottleneck(cold, 1., 1.)
    assert_array_equal(frozen.run([0., 1.]).entropy_production_kb, 0.)
    with pytest.raises(ArithmeticError, match='underflow'):
        frozen.linearized()
