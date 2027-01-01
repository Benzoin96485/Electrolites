"""Independent LPB screening checks, salt inputs and self-consistent response."""
import numpy as np
import pytest
from pyscf import gto, scf
from scipy.integrate import quad_vec

from benchmarks.isodensity_orca import WATER
from electrolites import drop, moist, moist_lpb, pressure


def water():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('options', [
    {}, dict(kappa=-1.), dict(kappa=np.nan), dict(kappa=np.inf), dict(kappa=True),
    dict(temperature=298.15), dict(ionic_strength=True), dict(ionic_strength=np.nan),
    dict(ionic_strength=-.05), dict(ionic_strength=np.inf), dict(ionic_strength='0.1'),
    dict(ionic_strength=.15, temperature=0.), dict(ionic_strength=0., temperature=-1.),
    dict(ionic_strength=.1, temperature=np.nan), dict(ionic_strength=.1, temperature=np.inf),
    dict(kappa=.3, ionic_strength=-.1), dict(kappa=0., temperature=0.),
])
def test_invalid_input(options):
    with pytest.raises(ValueError):
        moist.Continuum(water(), 'LPB', **options)


def test_priority_and_settings():
    mol = water()
    for opts in (dict(kappa=0.), dict(ionic_strength=0.), dict(temperature=300.)):
        with pytest.raises(ValueError, match='only to LPB'):
            moist.Continuum(mol, 'IEF-PCM', **opts)
    s = moist.Continuum(mol, 'LPB', 78.355, ionic_strength=.15)
    assert s.temperature == 298.15
    assert abs(s.kappa-.067434297) < 1.e-9
    options = s.settings()
    assert options['ionic_strength'] == .15 and options['kappa'] is None
    assert moist.Continuum(mol, **options).settings() == options
    for key, value in [('eps', s.eps*.25), ('temperature', s.temperature*.25),
                       ('ionic_strength', .6)]:
        other = moist.Continuum(mol, **{**options, key: value})
        assert abs(other.kappa-2.*s.kappa) < 1.e-14
    for k in (0., .2):
        explicit = moist.Continuum(mol, **{**options, 'kappa': k})
        assert explicit.kappa == k
        assert explicit.ionic_strength is explicit.temperature is None
        assert explicit.settings() == moist.Continuum(mol, 'LPB', 78.355, kappa=k).settings()


def gaussian_integral(r, x, kappa):
    """Convolve -exp(-k rho) with the radial Gaussian by direct quadrature.

    The r derivative acts on the Gaussian, including at coincident centers.
    """
    mu, weight = np.polynomial.legendre.leggauss(64)
    scale = x+kappa
    y = x*r

    def integrand(t):
        rho = t/scale
        z = x*rho
        a = weight*np.exp(-kappa*rho-z*z-y*y+2.*y*z*mu)
        return z*z*np.array([a.sum(), 2.*x*(a @ (z*mu-y))])

    integral, error = quad_vec(integrand, 0., 60., epsabs=1.e-14, epsrel=1.e-13)
    assert error < 2.e-11
    return -2.*x/np.sqrt(np.pi)/scale*integral


@pytest.mark.parametrize('kappa', [0., 1.e-8, .1, 3., 400.])
def test_gaussian_screening_derivatives(kappa):
    r = np.array([1.e-30, 1.e-7, .025, .55, 2.5, 6.])
    x = np.array([1., 10., 2., 3., .4, .8])
    exact = [gaussian_integral(d, xi, kappa) for d, xi in zip(r, x)]
    actual = moist._kernel(np, r, x, kappa, screening=True)
    np.testing.assert_allclose(np.array(actual).T, exact, atol=2.e-11, rtol=1.e-9)


def test_spherical_monopole():
    r, eps = 3.5, 6.
    mol = gto.M(atom='He', verbose=0)
    for kappa in (0., .25):
        errors = []
        for points in (110, 590):
            solvent = moist.Continuum(mol, 'LPB', eps, kappa=kappa)
            solvent.surface = drop.build([[0., 0., 0.]], [r], points)
            model = solvent._make_model(np, solvent.surface)
            v = np.full(points, 1./r)
            adj = model.adjoint(v)
            value = moist._screening_derivative(
                np, solvent.surface, adj['Y'][0], adj['Wk'][0], kappa)
            # A unit central charge and an ion-accessible exterior starting at r.
            exact = -.5/(eps*(1.+kappa*r)**2)
            errors.append(abs(value/exact-1.))
        assert errors[1] < .005 and errors[1] < errors[0]


@pytest.mark.parametrize('mode', ['ri', 'isodensity', 'uhf', 'pressure'])
def test_relaxed_parameters(mode):
    if mode == 'uhf':
        mol = gto.M(atom='N 0 .01 .1; H 0 .8 -.5; H .12 -.76 -.55',
                    spin=1, basis='sto-3g', verbose=0)
    else:
        mol = water()
    ref = dict(eps=14., ionic_strength=.3, temperature=309.)
    direction = dict(eps=6., ionic_strength=-.18, temperature=80.)

    def run(t):
        opts = {k: val+t*direction[k] for k, val in ref.items()}
        mf = scf.UHF(mol) if mode == 'uhf' else scf.RHF(mol)
        if mode == 'ri':
            mf = mf.density_fit(auxbasis='def2-universal-jfit', only_dfj=True)
            opts['esp'] = 'ri'
        if mode == 'isodensity':
            opts.update(cavity='ISODENSITY', point_potential=True)
        mf = moist.attach(mf, 'LPB', lebedev_order=11, **opts)
        if mode == 'pressure':
            mf = pressure.attach(mf, pv=1., gostshyp=2.)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
        assert mf.converged
        return mf

    wet = run(0.)
    model = wet.with_solvent.model
    info = wet.with_solvent.solver_info.copy()
    d = moist_lpb.parameter_derivatives(wet)
    assert model is wet.with_solvent.model and info == wet.with_solvent.solver_info
    expected = sum(d[k]*val for k, val in direction.items())
    step = .004
    p, m, pp, mm = [run(i*step).e_tot for i in (1, -1, 2, -2)]
    assert abs((8.*(p-m)-pp+mm)/(12.*step)-expected) < 2.e-9
    product = wet.with_solvent.kappa*d['kappa']
    assert abs(2.*ref['temperature']*d['temperature']+product) < 1.e-15
    assert abs(2.*ref['ionic_strength']*d['ionic_strength']-product) < 1.e-15
    assert abs(2.*ref['eps']*(d['eps']-d['eps_fixed_kappa'])+product) < 1.e-15


def ionic_case(**opts):
    mol = gto.M(atom='He .1 .02 1.3; H 0 0 0', charge=1, basis='sto-3g', verbose=0)
    return moist.attach(scf.RHF(mol), 'LPB', 25., lebedev_order=11, **opts)


def test_matrix_free_response():
    x = ionic_case(ionic_strength=.15).run(conv_tol=1.e-13)
    y = ionic_case(kappa=x.with_solvent.kappa, solver='iterative', storage='matrix_free',
                   solver_tol=1.e-12, solver_block_size=29).run(conv_tol=1.e-13)
    a, b = map(moist_lpb.parameter_derivatives, (x, y))
    assert abs(x.e_tot-y.e_tot) < 1.e-10
    assert b.keys() == {'eps', 'kappa'}
    assert abs(a['kappa']-b['kappa']) < 1.e-10
    assert abs(a['eps_fixed_kappa']-b['eps']) < 1.e-10


def test_right_limit():
    wet = ionic_case(ionic_strength=0.).run(conv_tol=1.e-13)
    d = moist_lpb.parameter_derivatives(wet)
    assert d['ionic_strength'] is None and d['temperature'] == 0.
    assert d['eps_fixed_kappa'] == d['eps']
    assert d['kappa'] < 0.
    slopes = []
    for h in (.01, .005, .0025):
        other = ionic_case(ionic_strength=h*h).run(conv_tol=1.e-13)
        slopes.append((other.e_tot-wet.e_tot)/h)
    errors = np.abs(np.subtract(slopes, d['sqrt_ionic_strength']))
    assert np.all((errors[:-1]/errors[1:] > 1.95) & (errors[:-1]/errors[1:] < 2.05))


def test_reject_nonstationary():
    wet = ionic_case(kappa=.15)
    with pytest.raises(ValueError, match='converged equilibrium'):
        moist_lpb.parameter_derivatives(wet)
    wet.run()
    wet.with_solvent.equilibrium_solvation = False
    for mf in (wet, wet.undo_solvent()):
        with pytest.raises(ValueError, match='converged equilibrium'):
            moist_lpb.parameter_derivatives(mf)
