"""Magnetometry at measured points, weighted fits and ORCA 7 diagnostics."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from electrolites import aniso, aniso_data as ad, qdpt

G = 2.13
C = aniso.MOLAR*aniso.MUB_CM/aniso.KB_CM


def half(g=G):
    spin = qdpt._spin(.5)
    return aniso.SpinOrbitModel(np.zeros(2), spin, (g-aniso.GE)*spin)


def dimer_data(j, zj):
    """Four-state partition sum and a scalar molecular field, no matrices."""
    t = np.array([29., 2.5, 4.37, 10.3, 2.5])
    k = aniso.KB_CM*t
    response = 2/(k*(3+np.exp(-j/k)))
    x = ad.Measurements('chi_t', t, C*k*G**2*response/(1-zj*response),
                        sigma=[.1, .008, .02, .03, .015])
    b = np.array([.52, 0., -.8, 3.7])
    tm = np.array([2.3, 4.2])
    m = np.empty((len(tm), len(b)))
    for i, temp in enumerate(tm):
        kt = aniso.KB_CM*temp
        for kfield, field in enumerate(b):
            def residual(s):
                u = (G*aniso.MUB_CM*field+zj*s)/kt
                return s - 2*np.sinh(u)/(1+np.exp(-j/kt)+2*np.cosh(u))
            m[i, kfield] = G*brentq(residual, -1., 1.)
    return x, ad.Measurements('moment', tm[:, None], m, field=b, sigma=.025)


@pytest.mark.parametrize('zj', [0., -.16])
def test_lines_joint(zj):
    x, m = dimer_data(-3.27, zj)
    guess = [[-1., -.05], [-6., 0.]] if zj else [[-1.], [1.]]
    fit = ad.fit_lines([aniso.Center(half(), 2)]*2, [(0, 1, 0)], [x, m], guess,
                       order=3, fit_zj=bool(zj))
    assert_allclose([fit.parameters[0], fit.zj_cm], [-3.27, zj], atol=3e-9, rtol=0)
    assert fit.rank == len(guess[0]) and fit.dof == 13-fit.rank
    assert fit.chi_square < 1e-14
    assert np.all(fit.stderr > 0)  # Known absolute sigma even on noiseless data.
    assert_allclose(fit.comparisons[1].calculated, m.observed, atol=3e-10)
    assert_allclose(fit.comparisons[0].rmse(chi=True), 0., atol=1e-10)


def test_known_heteroscedastic_linear_solution_and_bound():
    # At B=0, chi*T is linear in p=g^2.
    y = np.array([.375, .385, .37, .40])
    s = np.array([.01, .02, .005, .10])
    x = ad.Measurements('chi_t', [5., 12., 5., 1.1], y, sigma=s)
    avg = np.average(y, weights=1/s**2)

    def build(p):
        return half(np.sqrt(p[0]))

    result = ad.fit(build, x, [3.])
    assert_allclose(result.parameters, [4*avg/C], rtol=1e-9)
    assert_allclose(result.stderr, [4/C/np.sqrt(np.sum(1/s**2))], rtol=1e-8)
    assert_allclose(result.chi_square, np.sum(((y-avg)/s)**2), rtol=1e-10)
    assert_allclose(result.comparisons[0].residual, avg-y, atol=1e-10)
    assert_allclose(result.comparisons[0].rmse(), np.sqrt(np.mean((avg-y)**2)))
    clipped = ad.fit(build, x, [3.], bounds=(2., 3.5))
    assert clipped.active_mask[0] == 1 and np.isnan(clipped.stderr[0])
    deficient = ad.fit(lambda p: half(p.sum()), x, [1., 1.])
    assert deficient.rank == 1 and np.isnan(deficient.covariance).all()


def test_joint_weight_changes_estimator():
    # An identity moment gives a linear signed offset while leaving dM/dB invariant.
    x = ad.Measurements('chi_t', [2., 5.], [.34, .37], sigma=[.03, .02])
    n = [0., 0., 2.]
    m = ad.Measurements('moment', 5., [.05, .07], field=0., sigma=[.01, .04], orientation=n)

    def model(p):
        h = half(np.sqrt(p[0]))
        h.orbital[2] -= p[0]*.02*np.eye(2)
        return aniso.SpinOrbitModel(h.energies_cm, h.spin, h.orbital)

    a = np.array([C/4, C/4, .02, .02])
    y = np.r_[x.observed, m.observed]
    s = np.r_[x.sigma, m.sigma]
    solution = np.sum(a*y/s**2)/np.sum((a/s)**2)
    fit = ad.fit(model, [x, m], [3.])
    assert_allclose(fit.parameters[0], solution, rtol=1e-8)
    assert_allclose(fit.stderr[0], 1/np.linalg.norm(a/s), rtol=1e-7)
    assert_allclose(fit.chi_square, np.linalg.norm((a*solution-y)/s)**2)


def test_single_center_mean_field_and_saturation():
    t = np.array([2.3, 1.7, 4.2])
    y = C*G**2/(4+.17/(aniso.KB_CM*t))
    obs = ad.Measurements('chi_t', t, y, sigma=.01)
    fit = ad.fit(lambda v: (half(), v[0]), obs, [0.], bounds=(-1., 0.))
    assert_allclose(fit.zj_cm, -.17, atol=1e-10)
    b = np.array([.3, 5., -4.6])
    u = G*aniso.MUB_CM*b/(2*aniso.KB_CM*t)
    for kind, values in [('ratio_t', aniso.MOLAR*t*G*np.tanh(u)/(2*b)),
                         ('chi_t', C*G**2/(4*np.cosh(u)**2))]:
        data = ad.Measurements(kind, t, values, field=b)
        assert_allclose(data.compare(half(), order=5).residual, 0., atol=2e-15)


@pytest.mark.parametrize('orientation', ['powder', 'xyz', [1., -1., .27]])
@pytest.mark.parametrize('zj', [0., -.05])
def test_local_high_states_and_signed_grid(orientation, zj):
    s = qdpt._spin(1.5)
    m = aniso.SpinOrbitModel.from_hamiltonian(5*s[2]@s[2]+.7*s[0]@s[0], s, .31*s)
    c = aniso.couple([aniso.Center(m, 2), aniso.Center(half(), 2)], [(0, 1, -.72)])
    t = np.array([4., 10.])[:, None]
    b = [-1., .4, 0., 1., .4]
    kw = dict(zj=zj, orientation=orientation, order=5)
    observed = c.field_susceptibility(t, b, **kw).moment_mu_b
    data = ad.Measurements('moment', t, observed+.01, field=b, orientation=orientation)
    result = data.compare(c, zj=zj, order=5)
    assert_allclose(result.residual, -.01, atol=2e-13)
    assert_allclose(result.rmse(axis=1), [.01, .01])
    assert_allclose(result.calculated[:, 0], -result.calculated[:, 3], atol=1e-12)
    with pytest.raises(ValueError, match='susceptibility'):
        result.rmse(chi=True)


def test_zero_limits_and_shapes():
    # A zero-field permanent moment in a single orientation makes M/B undefined.
    m = aniso.SpinOrbitModel(np.zeros(1), np.zeros((3, 1, 1)), np.ones((3, 1, 1)))
    assert ad.magnetization(m, 3., 0.).item() == 0.
    assert ad.magnetization(m, 3., 0., orientation=[0, 0, 1]).item() == -1.
    with pytest.raises(ValueError, match='undefined'):
        ad.Measurements('ratio_t', 3., .1, orientation='xyz').compare(m)
    with pytest.raises(RuntimeError, match='ordering'):
        ad.magnetization(half(), .1, 0., zj=1.)
    with pytest.raises(ValueError):
        ad.Measurements('moment', [[2.], [4.]], [1., 2.])
    with pytest.raises(ValueError):
        ad.Measurements('moment', 2., [1., 2.], sigma=np.ones(3))
    with pytest.raises(ValueError, match='sigma'):
        ad.fit(lambda x: half(x[0]), ad.Measurements('moment', 2., 1.), [2.])
    with pytest.raises(ValueError, match='parameters'):
        ad.fit(lambda x: half(x.sum()), ad.Measurements('moment', 2., 1., sigma=.1), [1., 1.])
    with pytest.raises(ValueError, match='groups'):
        ad.fit_lines([], [(0, 1, 1)], [], [-.5])
    with pytest.raises(ValueError, match='guess'):
        ad.fit_lines([], [(0, 1, 0)], [], [-.5], fit_zj=True)


@pytest.mark.parametrize('invalid', [dict(temperature=0.), dict(temperature=-1.),
                                    dict(observed=np.nan), dict(field=np.inf),
                                    dict(orientation=[0., 0., 0.]), dict(observable='X'),
                                    dict(sigma=-1.), dict(sigma=0.), dict(sigma=1j)])
def test_invalid(invalid):
    args = dict(observable='moment', temperature=2., observed=.5)
    with pytest.raises(ValueError):
        ad.Measurements(**(args | invalid))


def test_batched_tiny_power_series_and_repeated_fields():
    t = np.array([2., 4., 5., 7.])[:, None]
    fields = np.array([1.e-19, .3, -.2, .3, -.2, -.7])
    model = half()
    m = ad.magnetization(model, t, fields, order=5)
    ref = G/2*np.tanh(G*aniso.MUB_CM*fields/(2*aniso.KB_CM*t))
    assert_allclose(m, ref, rtol=1e-13, atol=0.)
    ratio = ad.Measurements('ratio_t', t, aniso.MOLAR*t*ref/fields, field=fields)
    assert_allclose(ratio.compare(model, order=5).residual, 0., atol=3e-14)
    assert_allclose(ad.magnetization(model, 2., 1.e-19, order=5), ref[0, 0], rtol=1e-13)


def test_native_data_and_printed_errors():
    from benchmarks import aniso_data as bench

    archive, co = bench.replay()
    cases = archive['cases']
    for row in cases.values():
        assert_allclose(bench.printed_rmse(row), np.asarray(row['deviations'], float),
                        rtol=0., atol=5.1e-9)
    assert cases['both']['grid_ignored'] == ['TINT', 'HINT']
    for key in ['temperature', 'field', 'moment', 'chi_t', 'deviations']:
        assert cases['both'][key] == cases['co'][key]
    assert cases['co']['field'][0] == .0001
    assert cases['signed']['field'][:2] == [.35, .0001]
    assert cases['tiny']['field'][:2] == [.00001, .00008]
    assert cases['zeroT']['deviations'][1] == 'Infinity'
    with pytest.raises(ValueError, match='positive'):
        bench.compare(cases['zeroT'], co, requested=True)
    row = cases['positive']
    xt, m = bench.compare(row, co, requested=True)
    assert_allclose(xt.calculated, row['chi_t'], rtol=6.6e-6, atol=0.)
    assert_allclose(m.calculated, row['moment'], rtol=0., atol=1e-7)
    assert_allclose(m.rmse(axis=1), row['deviations'][2:], rtol=0., atol=3e-8)
