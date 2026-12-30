"""Independent state sums, photon observables and ORCA 7 ESD controls."""
from copy import copy

import numpy as np
import pytest
from pyscf.data import nist
from scipy.integrate import quad
from scipy.special import voigt_profile
from scipy.stats import poisson

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.vibronic import cases, compare, inputs, rraman, run
from electrolites import vibronic as vb
from electrolites import _vibronic_ht as ht

CASES = cases()
WN = nist.HARTREE2WAVENUMBER
KT = nist.BOLTZMANN/nist.HARTREE2J*WN


def _rate(grid):
    return 4/3*nist.ALPHA**3*(grid/WN)**3*nist.HARTREE2J/nist.HBAR


@pytest.mark.parametrize('gamma,sigma', [(200., 0.), (0., 80.), (62., 140.)])
def test_isolated_line_and_finite_window(gamma, sigma, spectral_backend):
    # The endpoints deliberately cut the line asymmetrically. The user grid
    # is too sparse for its trapezoidal integral to give the correct rate.
    grid = np.array([15700., 16811., 16999., 17000., 17023.25, 17250.])
    r = vb.spectrum([604.], [0.], 17000., [1., 2., -1.], grid=grid, gamma=gamma, sigma=sigma,
                    backend=spectral_backend)

    def line(x):
        return 6.*voigt_profile(x-17000., sigma, gamma)

    f = 2./3*grid/WN*line(grid)
    rate = _rate(grid)*line(grid)
    np.testing.assert_allclose(r['oscillator_density'], f, atol=1e-17)
    np.testing.assert_allclose(r['absorption']*4.32e-9, f, rtol=.002, atol=1e-17)
    np.testing.assert_allclose(r['rate_density'], rate, atol=1e-8)
    np.testing.assert_allclose(r['fluorescence'], rate*grid*nist.HARTREE2J/WN, atol=1e-26)
    expect_f = quad(lambda x: 2./3*x/WN*line(x), grid[0], grid[-1])[0]
    expect_rate = quad(lambda x: _rate(x)*line(x), grid[0], grid[-1])[0]
    np.testing.assert_allclose(r['oscillator_strength'], expect_f, rtol=1e-11)
    np.testing.assert_allclose(r['radiative_rate'], expect_rate, rtol=1e-11)


@pytest.mark.parametrize('temperature', [0., 298.15, 850.])
def test_thermal_poisson_sum_and_large_grid(temperature, spectral_backend):
    grid = np.linspace(0., 34000., 18351)
    nu, k, e00 = 530., -1.6, 18500.
    options = dict(temperature=temperature, gamma=90., sigma=40., backend=spectral_backend)
    r = vb.spectrum([nu], [k], e00, [1., 0., 0.], grid=grid, **options)
    thermal = 1./np.expm1(nu/(KT*temperature)) if temperature else 0.
    levels = np.arange(32)
    prob = np.outer(poisson.pmf(levels, .5*k*k*(1.+thermal)), poisson.pmf(levels, .5*k*k*thermal))
    assert abs(prob.sum()-1.) < 1e-14
    offset = (nu*np.subtract.outer(levels, levels)).ravel()
    idx = np.unique(np.r_[0, 8191, 8192, 16384, np.arange(7600, 12800, 83), len(grid)-1])
    x = grid[idx]
    for sign, key, weight in ((1., 'oscillator_density', 2./3*x/WN), (-1., 'rate_density', _rate(x))):
        strength = voigt_profile(x[:, None]-e00-sign*offset, 40., 90.) @ prob.ravel()
        np.testing.assert_allclose(r[key][idx], strength*weight, atol=2e-10*r[key].max(), rtol=0.)
    sparse = vb.spectrum([nu], [k], e00, [1., 0., 0.], grid=x, **options)
    np.testing.assert_allclose(r['radiative_rate'], sparse['radiative_rate'], rtol=1e-12)
    assert r['fluorescence'][0] == r['absorption'][0] == 0.


def _basis(points, levels):
    def polynomials(x):
        h = [np.ones_like(x), np.sqrt(2.)*x]
        for n in range(2, levels):
            h.append(np.sqrt(2./n)*x*h[-1]-np.sqrt(1.-1./n)*h[-2])
        return np.array(h)

    return (polynomials(points[0])[:, None]*polynomials(points[1])).reshape(levels**2, -1)


@pytest.mark.parametrize('temperature', [0., 415.])
def test_mixed_modes_with_linear_dipole(temperature, spectral_backend):
    # Integrate oscillator wavefunctions directly in two coordinates. The
    # transition dipole is inside the matrix element, before squaring.
    f, fe = np.array([975., 1500.]), np.array([1190., 1320.])
    rot = np.array([[.8, -.6], [.6, .8]])
    k, mu = np.array([.43, -.63]), np.array([.2, -.7, .1])
    deriv = np.array([[-.3, .2, .04], [.1, .1, -.2]])
    grid = np.linspace(20134., 31678., 27)
    r = vb.spectrum(f, k, 26000., mu, grid=grid, gamma=200., sigma=70., temperature=temperature,
                    excited_frequency=fe, duschinsky=rot, dipole_derivative=deriv, backend=spectral_backend)
    x, weights = np.polynomial.hermite.hermgauss(46)
    e = np.array(np.meshgrid(x, x, indexing='ij')).reshape(2, -1)
    scale = rot*np.sqrt(f[:, None]/fe)
    g = scale @ e+k[:, None]
    fac = np.outer(weights, weights).ravel()*np.sqrt(abs(np.linalg.det(scale)))/np.pi
    fac *= np.exp(.5*(e**2-g**2).sum(axis=0))
    levels = 17
    gs, es = _basis(g, levels), _basis(e, levels)
    intensity = sum(((gs*(fac*axis)) @ es.T)**2 for axis in (mu+g.T @ deriv).T)
    n = np.arange(levels)
    eg = np.add.outer(f[0]*n, f[1]*n).ravel()
    ee = np.add.outer(fe[0]*n, fe[1]*n).ravel()
    energy = 26000.+ee[None, :]-eg[:, None]
    lines = voigt_profile(grid[:, None]-energy.ravel(), 70., 200.)

    def population(level):
        w = np.exp(-level/(KT*temperature)) if temperature else level == 0.
        return w/w.sum()

    osc = 2./3*grid/WN*(lines @ (intensity*population(eg)[:, None]).ravel())
    rate = _rate(grid)*(lines @ (intensity*population(ee)).ravel())
    np.testing.assert_allclose(r['oscillator_density'], osc, atol=2e-9*osc.max(), rtol=0.)
    np.testing.assert_allclose(r['rate_density'], rate, atol=2e-9*rate.max(), rtol=0.)


def test_origin_phase_and_parallel_limit():
    k, d = np.array([.7, -.5]), np.array([[.2, -.3, .5], [-.1, .4, .15]])
    mu = np.array([.4, .3, -.5])
    opts = dict(frequency=[390., 1210.], grid=np.linspace(10000., 31000., 201), temperature=650.,
                e00=20000., gamma=0., sigma=150.)
    a = vb.spectrum(displacement=k, transition_dipole=mu, dipole_derivative=d, **opts)
    b = vb.spectrum(displacement=k, transition_dipole=mu+k @ d, dipole_derivative=d,
                    dipole_origin='excited', duschinsky=np.diag([1., -1.]), **opts)
    c = vb.spectrum(displacement=-k, transition_dipole=-mu, dipole_derivative=d, **opts)
    fc = vb.spectrum(displacement=k, transition_dipole=mu, **opts)
    for key in ('absorption', 'fluorescence'):
        assert a[key+'_ht'].min() < 0. < a[key+'_ht'].max()
        for y in (b[key], c[key], a[key+'_ht']+fc[key]):
            np.testing.assert_allclose(a[key], y, atol=a[key].max()*1e-10, rtol=0.)
        np.testing.assert_allclose(a[key+'_fc'], fc[key], atol=fc[key].max()*1e-10)


@pytest.mark.parametrize('real', ['neither', 'dipole', 'slope'])
def test_complex_transition_and_origin(real, spectral_backend):
    k = np.array([.4, -.6])
    mu = np.array([.32-.41j, .08j, -.62])
    d = np.array([[.2j, -.3, .5], [-.1, .4j, .15]])
    if real == 'dipole':
        mu = mu.real
    if real == 'slope':
        d = d.real
    opts = dict(frequency=[590., 1410.], displacement=k, e00=20000., gamma=110., temperature=430.,
                backend=spectral_backend, grid=[15000., 18000., 20000., 21013., 25000.])

    def result(mu, slope, origin='ground'):
        return vb.spectrum(**opts, transition_dipole=mu, dipole_derivative=slope, dipole_origin=origin)

    ref = result(mu, d)
    assert ref['spectral_backend'] == spectral_backend
    np.testing.assert_array_equal(ref['transition_dipole'], mu)
    np.testing.assert_array_equal(ref['dipole_derivative'], d)
    a, b = result(mu.real, d.real), result(mu.imag, d.imag)
    phase = np.exp(-2.2j)
    rotated = result(mu*phase, d*phase)
    shifted = result(mu+k @ d, d, 'excited')
    fc = result(mu, None)
    for key in ('oscillator_strength', 'radiative_rate', 'absorption', 'fluorescence'):
        for val in (a[key]+b[key], rotated[key], shifted[key]):
            np.testing.assert_allclose(ref[key], val, rtol=1e-11, atol=0.)
    for key in ('absorption', 'fluorescence'):
        np.testing.assert_allclose(ref[key+'_fc'], fc[key], rtol=1e-11, atol=0.)
        np.testing.assert_allclose(ref[key+'_ht'], rotated[key+'_ht'], rtol=1e-11, atol=0.)


def test_dark_electronic_transition():
    x = np.arange(16000., 24001., 10.)
    r = vb.spectrum([900.], [0.], 20000., [0., 0., 0.], grid=x, temperature=0., gamma=0., sigma=60.,
                    dipole_derivative=[[.2, -.1, .4]])
    assert not r['absorption_fc'].any() and not r['fluorescence_fc'].any()
    assert x[np.argmax(r['absorption'])] == 20900.
    assert x[np.argmax(r['fluorescence'])] == 19100.
    np.testing.assert_allclose(r['oscillator_strength'], 2/3*20900./WN*.105, rtol=1e-10)


@pytest.mark.parametrize('name', CASES)
def test_orca_printed_modes(name, spectral_backend):
    row = CASES[name]
    metrics = compare(row, run(row, spectral_backend=spectral_backend))
    mixed = 'es' in row['model']
    assert metrics['absorption'] < (.007 if mixed else .0012)
    assert metrics['fluorescence'] < (.007 if mixed else .0045)
    assert metrics['rate'] < (.0081 if mixed else .0055)
    if mixed:
        assert max(metrics['absorption_shape'], metrics['fluorescence_shape']) < .0008
    else:
        assert max(metrics['absorption_limit'], metrics['fluorescence_limit']) < 3e-5
        assert metrics['rate_limit'] < 1e-5


@pytest.mark.parametrize('name', ['h2o-ht', 'nh2', 'tdhf', 'root3', 'mixj', 'flat'])
def test_electronic_and_cartesian_models(name):
    row = CASES[name]
    result = run(row, electronic=True)
    metrics = compare(row, result)
    assert metrics['e00'] < 2.3
    assert max(metrics['absorption'], metrics['fluorescence']) < .007
    assert metrics['rate'] < .0081
    for value in result.values():
        if 'ht_roots' in value:
            assert np.all(value['ht_roots'] == 1)
            assert abs(value['ht_overlaps']).min() > .99
        if 'duschinsky' in value:
            np.testing.assert_allclose(abs(value['duschinsky']), np.abs(row['model']['duschinsky']), atol=1e-6)


def test_root_permutation_sign_and_ambiguity():
    row = CASES['h2o']['model']
    mol, _, _ = inputs(row)
    td = rraman.td_driver(row, mol, gpu=False)
    ref = ht._normalized(td, 1, mol.intor_symmetric('int1e_ovlp'))
    trial = copy(td)
    x, y = td.xy[0]
    trial.xy = [td.xy[1], (-x, -y), td.xy[2]]
    mu, root, score = ht._match(ref, mol, trial)
    assert root == 2 and score < -.9999
    np.testing.assert_allclose(mu, td.transition_dipole()[0], atol=1e-12)
    trial.e = td.e.copy()
    trial.e[0] = trial.e[1]
    with pytest.raises(RuntimeError, match='degenerate'):
        ht._match(ref, mol, trial)
    trial.xy[0] = td.xy[0]
    with pytest.raises(RuntimeError, match='ambiguous'):
        ht._match(ref, mol, trial)


@pytest.mark.parametrize('kw', [
    dict(backend='automatic'), dict(transition_dipole=[1., 0., complex(1., np.nan)]),
    dict(dipole_derivative=[[0., complex(0., np.inf), 0.]]),
    dict(grid=[-1., 2.]), dict(grid=[1., 1.]), dict(grid=[1.]), dict(grid=[1., np.nan]),
    dict(grid=[5., 2.]), dict(dipole_derivative=[1., 2., 3.]), dict(gamma=0.), dict(temperature=-1.),
    dict(sigma=np.inf), dict(dipole_origin='midpoint'), dict(duschinsky=[[0.]]),
    dict(excited_frequency=[1000., 2000.]), dict(e00=0.), dict(displacement=[1., 1.]),
])
def test_invalid_input(kw):
    options = dict(frequency=[1000.], displacement=[-.5], e00=20000., transition_dipole=[1., 1., 1.],
                   grid=[1000., 20000.])
    with pytest.raises(ValueError):
        vb.spectrum(**dict(options, **kw))


def test_derivative_options():
    for options in (dict(spectral_backend='cuda'), dict(ht_step=0.), dict(ht_step=.02, dipole_derivative=np.zeros((3, 3))),
                    dict(dipole_origin='excited'), dict(dipole_origin='unknown', ht_step=.02)):
        with pytest.raises(ValueError):
            vb.from_td(None, grid=[1., 2.], **options)


def test_hydrogen_translation_and_dipole_slope():
    # A rigid translation changes the relative sign in some ORCA 7.0.0 HT
    # outputs. Keep both groups, including the unshifted case. The positive
    # slope of |mu| along bond extension follows from independent TDA points.
    row = CASES['h2-ht']
    cases_by_sign = {}
    for value in row['translations']:
        sign = np.sign(value['dipole_z']*value['derivative_z'])
        cases_by_sign.setdefault(sign, []).append(value)
    assert set(cases_by_sign) == {-1., 1.}
    lo, hi = cases_by_sign[1.][0], cases_by_sign[-1.][0]
    assert lo['rate'] == row['fluorescence']['rate']
    assert hi['rate'] > 2.*lo['rate']
    rate_limit = 2*hi['rate']-hi['coarse_rate']
    target = row['fluorescence']
    for shift in (0., lo['shift_bohr'], hi['shift_bohr']):
        model = row['model']
        mol, h, mass = inputs(model)
        mol.set_geom_(mol.atom_coords()+[0, 0, shift], unit='Bohr')
        td = rraman.td_driver(model, mol, gpu=False)
        xyz = mol.atom_coords().copy()
        coeff, energies = td._scf.mo_coeff.copy(), td.e.copy()
        r = vb.from_td(td, grid=np.linspace(*target['grid']), hessian=h, mass=mass, ht_step=.01,
                       temperature=row['temperature'], gamma=row['gamma'], sigma=row['sigma'])
        np.testing.assert_array_equal(mol.atom_coords(), xyz)
        np.testing.assert_array_equal(td._scf.mo_coeff, coeff)
        np.testing.assert_array_equal(td.e, energies)
        slope = np.sign(r['displacement'][0])*r['dipole_derivative'][0] @ r['transition_dipole']
        # ORCA single points at dimensionless stretch +/-0.05.
        np.testing.assert_allclose(slope/np.linalg.norm(r['transition_dipole']),
                                   (1.35613-1.34054)/.1, atol=5e-5)
        np.testing.assert_allclose(r['radiative_rate'], rate_limit, rtol=2e-6)
