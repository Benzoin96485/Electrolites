"""Signed vibronic spectra, independent oscillator sums and electronic controls."""
import json

import numpy as np
import pytest
from pyscf.data import nist
from scipy.integrate import quad
from scipy.special import eval_hermite, factorial, voigt_profile

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.chiroptical import DATA, compare, compare_moments, inputs, replay_ht, run, scf_driver
from electrolites import chiroptical as cp, ops, phosphorescence, soc_td, vibronic

CASES = json.loads(DATA.read_text())['cases']
WN = nist.HARTREE2WAVENUMBER
A = nist.ALPHA
J = nist.HARTREE2J/WN
GRID = np.linspace(15000., 23500., 241)
D = np.array([.4+.2j, -.8j, .1])
M = np.array([.2j, .3+.1j, .1-.3j])
DD = np.array([[.2, -.3j, .05], [.1j, .4, .2]])
DM = np.array([[-.1j, .03, .1], [.2, -.4j, .04j]])


def _rate(nu):
    return 4./3*A**3*(nu/WN)**3*nist.HARTREE2J/nist.HBAR


def _close(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, atol=tol*np.max(abs(b)), rtol=0.)


@pytest.mark.parametrize('sign', [-1, 1])
def test_isolated_band_sign_and_integrated_photon_rate(sign, spectral_backend):
    grid = np.array([18000., 18150., 18210., 18400., 19500.])
    d, m = [1., 0., 0.], [sign*1j, 0., 0.]
    r = cp.spectrum([750.], [0.], 18200., d, m, grid=grid, gamma=120., sigma=70., backend=spectral_backend)

    def line(nu):
        return -sign*4*A*voigt_profile(nu-18200., 70., 120.)

    assert r['rotatory_strength'] == -sign
    np.testing.assert_allclose(r['g_abs'], -sign*4*A/(1+A*A))
    np.testing.assert_allclose(r['g_lum'], r['g_abs'])
    _close(r['cpl'], line(grid)*_rate(grid)*grid*J)
    np.testing.assert_allclose(r['cd']*4.32e-9, 2./3*grid/WN*line(grid), rtol=.002)
    direct = quad(lambda x: line(x)*_rate(x), grid[0], grid[-1])[0]
    np.testing.assert_allclose(r['differential_rate'], direct, rtol=1e-10)
    np.testing.assert_allclose(r['differential_oscillator_strength'],
                               quad(lambda x: 2./3*x/WN*line(x), grid[0], grid[-1])[0], rtol=1e-9)


def test_dark_and_maximally_polarized_lines(spectral_backend):
    grid = np.array([0., 19000., 20000.])
    for d, expected in ((0., 0.), (A, 2.), (-A, -2.)):
        r = cp.spectrum([980.], [0.], 19000., [d, 0., 0.], [-1j, 0., 0.],
                        grid=grid, gamma=0., sigma=35., backend=spectral_backend)
        for key in ('g_abs', 'g_lum'):
            assert np.isnan(r[key][[0, 2]]).all()
            assert r[key][1] == pytest.approx(expected)
    dark = cp.spectrum([600.], [1.], 19000., [0.]*3, [0.]*3, grid=grid, backend=spectral_backend)
    assert np.isnan(dark['g_lum']).all() and not dark['cd'].any()


@pytest.mark.parametrize('fe', [1100., 1360.])
@pytest.mark.parametrize('temperature', [0., 510.])
def test_direct_wavefunction_products(fe, temperature, spectral_backend):
    # Integrate each complex matrix element against the oscillator
    # wavefunctions before forming Im(d_nm . m_nm*). No time transform.
    freq, k, gap = 1100., -.72, 19300.
    grid = np.array([15700., 16500., 18743., 19300., 20430., 23100.])
    args = dict(excited_frequency=[fe]) if fe != freq else {}
    r = cp.spectrum([freq], [k], gap, D, M, grid=grid, gamma=110., sigma=35.,
                    temperature=temperature, dipole_derivative=DD[:1],
                    magnetic_derivative=DM[:1], backend=spectral_backend, **args)
    x, w = np.polynomial.hermite.hermgauss(64)
    scale = np.sqrt(freq/fe)
    g = scale*x+k
    weight = w*np.exp(.5*(x*x-g*g))*np.sqrt(scale/np.pi)
    n = np.arange(24)

    def basis(coord):
        return eval_hermite(n[:, None], coord)/np.sqrt(2.**n*factorial(n))[:, None]

    ground, excited = basis(g), basis(x)

    def matrix(mu, grad):
        return np.stack([(ground*(weight*axis)) @ excited.T for axis in (mu+g[:, None]*grad).T])

    strength = 4*A*(matrix(D, DD[0])*matrix(M, DM[0]).conj()).sum(axis=0).imag
    offset = gap+n[None, :]*fe-n[:, None]*freq
    lines = voigt_profile(grid[:, None]-offset.ravel(), 35., 110.)

    def pop(f):
        q = np.exp(-n*f*J/(nist.BOLTZMANN*temperature)) if temperature else n == 0
        return q/q.sum()

    eps = np.pi*A*A*nist.BOHR_SI*nist.AVOGADRO/(10*np.log(10.))
    _close(r['cd'], eps*(2./3)*grid/WN*(lines @ (strength*pop(freq)[:, None]).ravel()))
    _close(r['cpl'], _rate(grid)*grid*J*(lines @ (strength*pop(fe)).ravel()))


@pytest.mark.parametrize('mixed', [True, False])
def test_phase_origin_and_polarization_identity(mixed, spectral_backend):
    k = np.array([.4, -.7])
    args = dict(frequency=[592., 1010.], displacement=k, e00=18700., grid=GRID,
                gamma=80., sigma=100., temperature=475., backend=spectral_backend)
    if mixed:
        args.update(excited_frequency=[610., 940.], duschinsky=[[.8, -.6], [.6, .8]])
    r = cp.spectrum(**args, transition_dipole=D, magnetic_dipole=M, dipole_derivative=DD,
                    magnetic_derivative=DM)
    phase = np.exp(.92j)
    b = cp.spectrum(**args, transition_dipole=phase*(D+k @ DD), magnetic_dipole=phase*(M+k @ DM),
                    dipole_derivative=phase*DD, magnetic_derivative=phase*DM, dipole_origin='excited')
    fc = cp.spectrum(**args, transition_dipole=D, magnetic_dipole=M)
    # Difference of positive squared moments at opposite helicities.
    def helicity(sign, prop):
        mu = D+sign*1j*A*M
        deriv = DD+sign*1j*A*DM
        return sum(vibronic.spectrum(**args, transition_dipole=fn(mu), dipole_derivative=fn(deriv))[prop]
                   for fn in (np.real, np.imag))

    for key, prop in [('cd', 'absorption'), ('cpl', 'fluorescence')]:
        _close(r[key], b[key])
        _close(r[key], helicity(1, prop)-helicity(-1, prop), 2e-9)
        _close(r[key+'_fc'], fc[key])
        _close(r[key+'_fc']+r[key+'_ht'], r[key])
    assert np.nanmax(abs(r['g_lum'])) <= 2.


def test_sublevel_weights_and_independent_complex_phases(spectral_backend):
    levels = np.array([18200., 18310., 18420.])
    d, m = np.array([D, -D, D]), np.array([M, M, -M])
    dd, dm = np.array([DD, -DD, DD]), np.array([DM, DM, -DM])
    phase = np.exp(1j*np.arange(3))[:, None]
    args = dict(frequency=[500., 925.], displacement=[.22, .7], grid=GRID, temperature=350.,
                gamma=120., e00=levels, backend=spectral_backend)
    r = cp.spectrum(**args, transition_dipole=d*phase, magnetic_dipole=m*phase,
                    dipole_derivative=dd*phase[:, None], magnetic_derivative=dm*phase[:, None])
    simple = phosphorescence.spectrum(**args, transition_dipole=d, dipole_derivative=dd)
    _close(r['luminescence'], simple['phosphorescence'])
    _close(r['radiative_rate'], simple['radiative_rate'])
    weight = np.exp(-(levels-levels.min())*J/(350*nist.BOLTZMANN))
    np.testing.assert_allclose(r['populations'], weight/weight.sum())
    for i in range(3):
        s = cp.spectrum(**dict(args, e00=levels[i]), transition_dipole=d[i], magnetic_dipole=m[i],
                        dipole_derivative=dd[i], magnetic_derivative=dm[i])
        _close(s['cpl'], r['sublevel_cpl'][i])
        _close(s['cd'], r['sublevel_cd'][i])
        _close(s['differential_rate'], r['sublevel_differential_rates'][i])
    _close(r['cd'], r['sublevel_cd'].sum(axis=0))
    _close(r['cpl'], r['populations'] @ r['sublevel_cpl'])
    cold = cp.spectrum(**dict(args, temperature=0.), transition_dipole=d, magnetic_dipole=m)
    np.testing.assert_array_equal(cold['populations'], [1., 0., 0.])
    chosen = cp.spectrum(**args, transition_dipole=d, magnetic_dipole=m, populations=[0., 5., 0.])
    _close(chosen['cpl'], chosen['sublevel_cpl'][1])


def test_mode_reflection_and_projected_measure(spectral_backend):
    args = dict(frequency=[790., 1210.], e00=19500., transition_dipole=D, magnetic_dipole=M,
                grid=GRID, gamma=95., excited_frequency=[630., 1140.], backend=spectral_backend)
    k = np.array([.2, .17])
    rot = np.array([[.95, -.21], [.22, .97]])
    r = cp.spectrum(**args, displacement=k, duschinsky=rot, dipole_derivative=DD, magnetic_derivative=DM)
    flip = np.diag([-1., 1.])
    s = cp.spectrum(**args, displacement=flip @ k, duschinsky=flip @ rot, dipole_derivative=flip @ DD,
                    magnetic_derivative=flip @ DM, measure='ground')
    for key in ('cd', 'cpl', 'differential_rate'):
        _close(s[key], abs(np.linalg.det(rot))*r[key])


@pytest.mark.parametrize('options', [
    dict(backend='cuda'), dict(frequency=[]), dict(frequency=[-2.]), dict(e00=-1.), dict(e00=[18500.]),
    dict(transition_dipole=np.zeros((2, 3))), dict(magnetic_dipole=[1., 2.]),
    dict(magnetic_dipole=M*np.nan), dict(transition_dipole=np.zeros((3, 3))),
    dict(magnetic_derivative=np.ones((2, 3))), dict(dipole_derivative=DD[:1]*np.nan),
    dict(populations=[1., 1., 1.]), dict(gamma=0., sigma=0.), dict(measure='orbital'),
    dict(dipole_origin='elsewhere'), dict(temperature=-1.), dict(grid=[1., 1.]),
])
def test_bad_input(options):
    kw = dict(frequency=[700.], displacement=[-.15], e00=18500., transition_dipole=D,
              magnetic_dipole=M, grid=GRID)
    with pytest.raises(ValueError):
        cp.spectrum(**dict(kw, **options))


@pytest.mark.parametrize('tda', [True, False])
def test_electronic_gauges_and_displaced_solver_settings(tda):
    row = CASES['per']
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol)
    (td,), _ = soc_td._solve_channels(mf, 4, tda, 'dense', 1e-10, 185, 1e-17, singlet_only=True)
    assert (td.conv_tol, td.max_cycle, td.lindep) == (1e-10, 185, 1e-17)
    sticks = ops.analyze(td)
    for gauge in ('length', 'velocity'):
        r = cp.from_td(td, 4, grid=GRID+55000., hessian=h, mass=mass, gauge=gauge, gamma=150.)
        np.testing.assert_allclose(r['rotatory_strength'], sticks['R_'+gauge][3], atol=1e-12)
    moved = cp._moments(td, 4, [5., -11., .7], 'velocity')
    np.testing.assert_allclose(np.vdot(moved[3:], moved[:3]).imag, sticks['R_velocity'][3], atol=1e-12)


@pytest.mark.parametrize('name', ['per', 'mirror', 'hsoh', 'hsoh2', 'hsoh3', 'tdhf', 'tdhf4',
                                  'so-mirror', 'cpp', 'cpp-tdhf', 'hsoh-ah'])
def test_signed_orca_controls(name):
    row = CASES[name]
    r = run(row, native=name == 'hsoh')
    for channel, values in compare(row, r).items():
        assert values['spectrum'] < .0015, channel
        assert values['spectrum_limit'] < .0012, channel
        if 'rate' in values:
            assert values['rate'] < .0025
            assert values['rate_limit'] < .0006
    if name in ('cpp', 'cpp-tdhf'):
        assert not r['include_spin']
        assert np.array_equal(r['soc_indices'], [1, 2, 3])
        assert np.any(r['sublevel_differential_rates'] < 0)
        assert np.any(r['sublevel_differential_rates'] > 0)
    elif name == 'hsoh-ah':
        assert r['dipole_origin'] == 'excited' and abs(r['ht_center_overlap']) > .7


def test_mirror_pair_and_spin_magnetic_term():
    a, b = (run(CASES[key], include_spin=True) for key in ('cpp', 'cpp-mirror'))
    for key in ('sublevel_cpl', 'differential_rate', 'rotatory_strength', 'cd'):
        _close(a[key], -b[key], 2e-5)
    for key in ('total_luminescence', 'total_absorption', 'populations'):
        _close(a[key], b[key], 2e-5)
    orbital = run(CASES['cpp'])
    _close(a['luminescence'], orbital['luminescence'], 2e-6)
    assert a['rotatory_strength'][0] < 0. < orbital['rotatory_strength'][0]


def test_joint_moment_derivative_against_smaller_step():
    row = CASES['hsoh-ht']
    a, b = run(row), run(dict(row, ht_step=.005))
    for key in ('cd', 'cpl', 'differential_rate'):
        _close(a[key], b[key], 7e-5)
    assert abs(a['ht_overlaps']).min() > .99
    np.testing.assert_array_equal(a['ht_roots'], b['ht_roots'])
    assert abs(a['differential_rate']-68262.) < 5.
    # Test the separate dispersive control against the external file.
    # The direct oscillator sum above checks the physical bilinear.
    test = compare(row, a, diagnose_ht=True)['hsoh-ht-CPF']
    physical = compare_moments(row, a)['hsoh-ht-CPF']
    assert physical['spectrum'] < .00012 and physical['rate'] < .00012
    assert test['diagnostic_limit'] < 2e-5
    assert test['diagnostic_rate_limit'] < 5e-5


@pytest.mark.parametrize('name', ['cpp-ht', 'hsoh-ht', 'hsoh-ecdht', 'per-ht', 'mirror-ht'])
def test_displaced_moment_replay(name, spectral_backend):
    row = CASES[name]
    raw = compare(row, replay_ht(row, spectral_backend=spectral_backend), diagnose_ht=True)
    for channel, values in raw.items():
        assert values['diagnostic_limit'] < 6e-5, channel
        assert values.get('diagnostic_rate_limit', 0.) < .0012, channel
    if name == 'cpp-ht':
        aligned = compare(row, replay_ht(row, align=True, spectral_backend=spectral_backend), diagnose_ht=True)
        assert aligned['cpp-ht-3']['diagnostic_limit'] > .009


def test_two_surface_options_and_invalid_calls():
    row = CASES['hsoh']
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol)
    td, _ = soc_td._solve_channels(mf, 4, True, 'auto', 1e-9, 200, None)
    grid = GRID+20000.
    a = cp.from_soc(*td, grid=grid, hessian=h, mass=mass, triplet_mol=mol, triplet_hessian=h,
                    adiabatic_energy=.18, gamma=300.)
    assert np.all(np.diff(a['e00']) > 0.)
    assert np.linalg.norm(a['displacement']) < 1e-9
    np.testing.assert_allclose(a['e00'], .18*WN+a['soc_shifts'], atol=1e-8)
    for kw in (dict(ht_step=0.), dict(ht_step=.01, magnetic_derivative=DM), dict(gauge='other'),
               dict(origin=[1., np.nan, 2.]), dict(dipole_origin='other')):
        with pytest.raises(ValueError):
            cp.from_td(td[0], grid=grid, **kw)
    for kw in (dict(include_spin=1), dict(triplet_mol=mol), dict(ht_step=.01, magnetic_derivative=DM)):
        with pytest.raises(ValueError):
            cp.from_soc(*td, grid=grid, **kw)
    with pytest.raises(ValueError):
        cp.run(mf, triplet='yes', grid=grid)
