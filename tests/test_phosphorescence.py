"""Triplet sublevel averaging, complex transition moments and SOC tracking."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf.data import nist
from scipy.special import voigt_profile
from scipy.stats import poisson

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.phosphorescence import DATA, compare, inputs, run, scf_driver
from benchmarks.soc_td_bench import reference
from electrolites import _soc_dipole, soc_td, vibronic
from electrolites import phosphorescence as ph

CASES = json.loads(DATA.read_text())['cases']
WN = nist.HARTREE2WAVENUMBER
JOULE = nist.HARTREE2J/WN
KT = nist.BOLTZMANN/JOULE
MU = np.array([[.2j, .3, 0], [.2, -.1j, 0], [0, 0, .5+.2j]])
GRID = np.linspace(11111., 25111., 201)


def _einstein(wavenumber):
    return 4/3*nist.ALPHA**3*(wavenumber/WN)**3*nist.HARTREE2J/nist.HBAR


@pytest.mark.parametrize('temperature', [0., 5., 298.15])
def test_resolved_gaussian_rates_and_thermal_weights(temperature, spectral_backend):
    origins = np.array([18004., 18000., 18000.])
    x = np.array([12000., 17996., 18000., 18004., 18231., 21000.])
    r = ph.spectrum([890.], [0.], origins, MU, grid=x, temperature=temperature, gamma=0., sigma=120.,
                    backend=spectral_backend)
    # Integrate the full Gaussian third moment. Both tails lie beyond 24 sigma.
    strengths = np.sum(abs(MU)**2, axis=1)
    k = _einstein(1.)*(origins**3+3*origins*120.**2)*strengths
    pop = np.array([np.exp(-4./(temperature*KT)) if temperature else 0., 1., 1.])
    pop /= pop.sum()
    y = strengths[:, None]*voigt_profile(x-origins[:, None], 120., 0.)*_einstein(x)
    np.testing.assert_allclose(r['populations'], pop)
    np.testing.assert_allclose(r['sublevel_rates'], k, rtol=2e-11)
    np.testing.assert_allclose(r['radiative_rate'], pop @ k, rtol=2e-11)
    np.testing.assert_allclose(r['rate_density'], pop @ y, atol=1e-9)
    np.testing.assert_allclose(r['sublevel_phosphorescence'], y*x*JOULE, atol=1e-25)


def test_same_gap_is_an_average_and_dark_states_count(spectral_backend):
    mu = np.zeros((3, 3), dtype=complex)
    mu[1, 2] = .07j
    options = dict(grid=GRID, temperature=0., gamma=110., sigma=65., backend=spectral_backend)
    r = ph.spectrum([1200.], [.6], 19000., mu, **options)
    s = ph.spectrum([1200.], [.6], 19000., mu, populations=[0., 5., 0.], **options)
    np.testing.assert_array_equal(r['sublevel_rates'][[0, 2]], 0.)
    np.testing.assert_allclose(s['radiative_rate'], 3*r['radiative_rate'])
    k = np.arange(20)
    lines = voigt_profile(GRID[:, None]-19000.+1200.*k, 65., 110.) @ poisson.pmf(k, .18)
    expected = .07**2*lines*_einstein(GRID)
    np.testing.assert_allclose(s['rate_density'], expected, atol=1e-11)
    dark = ph.spectrum([1200.], [.6], 19000., mu*0., **options)
    assert dark['radiative_rate'] == 0. and not dark['phosphorescence'].any()


def test_complex_dipole_interference_and_phase_invariance(spectral_backend):
    # The orthogonal real and imaginary parts must add incoherently.
    # Rephase each mixed state independently, including its derivative.
    d = np.roll(MU, 1, axis=1)[:, None, :]+.16j
    phases = np.exp(1j*np.array([.58, -1.88, .4]))
    opts = dict(grid=GRID, temperature=175., gamma=130., sigma=80.,
                excited_frequency=[1330.], duschinsky=[[-1.]], backend=spectral_backend)
    r = ph.spectrum([1190.], [.64], 18400., MU, dipole_derivative=d, **opts)
    other = ph.spectrum([1190.], [.64], 18400., MU*phases[:, None],
                        dipole_derivative=d*phases[:, None, None], **opts)
    for key in ('sublevel_phosphorescence', 'phosphorescence_ht', 'sublevel_rates'):
        np.testing.assert_allclose(other[key], r[key], atol=1e-11*abs(r[key]).max())
    for i in range(3):
        refs = [vibronic.spectrum([1190.], [.64], 18400., part(MU[i]), dipole_derivative=part(d[i]),
                                  **opts) for part in (np.real, np.imag)]
        for key in ('phosphorescence', 'phosphorescence_ht', 'phosphorescence_fc'):
            expected = sum(ref[key.replace('phosphorescence', 'fluorescence')] for ref in refs)
            np.testing.assert_allclose(r['sublevel_'+key][i], expected, atol=1e-10*abs(expected).max())
    np.testing.assert_allclose(r['phosphorescence_fc']+r['phosphorescence_ht'], r['phosphorescence'])


def test_nonorthogonal_coordinate_measure(spectral_backend):
    # Directly integrate the ground and triplet oscillator ground states
    # using the ground volume element at a non-unit coordinate scale.
    x, w = np.polynomial.hermite.hermgauss(64)
    j, k = 1.12, .44
    g = (x-k)/j
    integral = (w @ np.exp(.5*(x*x-g*g)))/np.sqrt(np.pi)
    options = dict(grid=[17000., 18000., 19000.], temperature=0., gamma=0., sigma=30., duschinsky=[[j]],
                   backend=spectral_backend)
    a = ph.spectrum([1000.], [k], 18000., np.eye(3), measure='ground', **options)
    b = ph.spectrum([1000.], [k], 18000., np.eye(3), **options)
    expected = integral**2*_einstein(18000.)/(np.sqrt(2*np.pi)*30.)
    np.testing.assert_allclose(a['rate_density'][1], expected, rtol=1e-10)
    np.testing.assert_allclose(a['radiative_rate'], j*b['radiative_rate'], rtol=1e-10)


def test_mixed_state_permutations_and_independent_phases():
    rng = np.random.default_rng(2407)
    u = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    ref = _soc_dipole._Manifold(np.arange(1, 4), .3, np.ones(3), MU, u, 1., np.arange(3.))
    perm = np.array([2, 0, 1])
    phase = np.exp(1j*np.array([.2, -.9, 2.1]))
    bra = np.exp(.75j)
    # Reverse the scalar parent sign, permute the three mixed states and
    # attach arbitrary phases to the states and to the ground determinant.
    trial = replace(ref, dipoles=MU[perm]*phase[:, None]*bra.conjugate(),
                    projection=-u[:, perm]*phase, ground=bra)
    mu, indices, score = _soc_dipole._align(ref, trial, -1.)
    np.testing.assert_allclose(mu, MU, atol=1e-14)
    np.testing.assert_array_equal(indices, np.argsort(perm)+1)
    np.testing.assert_allclose(score, 1.)
    with pytest.raises(RuntimeError, match='degenerate'):
        _soc_dipole._align(ref, replace(trial, levels=np.array([1., 1., 3.])), 1.)
    rot = np.array([[1., 1., 0.], [-1., 1., 0.], [0., 0., np.sqrt(2.)]])/np.sqrt(2.)
    with pytest.raises(RuntimeError, match='ambiguous'):
        _soc_dipole._align(ref, replace(trial, projection=u @ rot), 1.)


def test_mixed_state_selection_requires_an_isolated_parent():
    labels = ((0, 0, 0), (1, 0, 0), (2, 1, 1), (2, 1, 0), (2, 1, -1))
    energies = np.array([0., .2, .1, .1, .1])
    u = np.eye(5)[:, [0, 2, 1, 3, 4]]
    soc = soc_td.Spectrum(labels, energies, np.zeros((5, 5)), np.arange(5.), u, np.zeros((3, 5, 5)), {})
    np.testing.assert_array_equal(_soc_dipole.manifold(soc, 1).indices, [1, 3, 4])
    with pytest.raises(ValueError, match='one-based'):
        _soc_dipole.manifold(soc, 0)
    u[:, [1, 2]] = u[:, [1, 2]] @ (np.array([[1., -1.], [1., 1.]])/np.sqrt(2.))
    with pytest.raises(ValueError, match='isolated'):
        _soc_dipole.manifold(soc, 1)


@pytest.mark.parametrize('name', ['h2o', 'h2co'])
def test_response_singles_dipoles(name):
    mf, controls = reference(name)
    projected = soc_td.run(mf, tda=False)
    response = soc_td.run(mf, tda=False, dipole_model='response')
    triplets = response.weights[5:, 1:].sum(axis=0) > .5
    strengths = np.array(controls['rpa']['strengths'])
    np.testing.assert_allclose(response.oscillator_strengths[triplets], strengths[triplets], atol=2e-9, rtol=0.)
    np.testing.assert_allclose(response.energies, projected.energies, atol=1e-12)
    np.testing.assert_allclose(response.dipoles, response.dipoles.conj().transpose(0, 2, 1), atol=1e-12)
    assert projected.metadata['dipole_model'] == 'projected'
    if name == 'h2co':
        assert abs(projected.oscillator_strengths[0]-strengths[0]) > 2e-8


@pytest.mark.parametrize('name', CASES)
def test_orca_phosphorescence_replay(name, spectral_backend):
    row = CASES[name]
    metrics = compare(row, run(row, spectral_backend=spectral_backend))
    # ORCA prints small dipole derivatives to only six decimal places.
    tol = .004 if name.endswith('-ht') else 2e-5
    assert max(metrics['rate_limit'], metrics['profile_limit']) < tol
    assert metrics['populations'] < 1e-12


@pytest.mark.parametrize('name', ['water-ht', 'tdhf-ht', 't2', 'nh3-parallel', 'h2cs-aligned', 'cf2', 'sih2'])
def test_electronic_sublevel_rates(name):
    row = CASES[name]
    result = run(row, electronic=True)
    errors = compare(row, result)
    assert errors['profile_limit'] < .0012 and errors['rate_limit'] < .0002
    assert errors['splitting'] < .0003
    assert np.min(result['triplet_weights']) > .98
    if name.endswith('-ht'):
        assert np.min(result['ht_soc_overlaps']) > .99
        assert np.all(result['ht_roots'] == 1)
        assert result['sublevel_rates'][0] > 1.
    if name == 't2':
        np.testing.assert_array_equal(result['soc_indices'], [5, 6, 7])
    if name == 'h2cs-aligned':
        assert row['temperature'] == 5. and row['vibrational_temperature'] == 0.
        assert .12 < result['populations'][-1] < .13


def test_resolved_gaps_and_two_minima():
    row = CASES['cf2']
    assert row['adiabatic_cm'] == float(row['input'].split(' dele ')[1].split()[0])
    r = run(row, electronic=True, resolve_splitting=True, measure='normalized')
    np.testing.assert_allclose(np.diff(r['e00']), np.diff(r['soc_levels']), rtol=1e-9)
    mol, h, mass = inputs(row)
    tri, he, _ = inputs(row['triplet'])
    gaps = (row['adiabatic_cm']+r['soc_shifts'])/WN
    s = ph.adiabatic_hessians(mol, h, tri, he, gaps, r['transition_dipole'], mass=mass, grid=r['grid'],
                              temperature=r['temperature'], gamma=r['gamma'], sigma=r['sigma'])
    np.testing.assert_allclose(s['sublevel_rates'], r['sublevel_rates'], rtol=1e-10)
    np.testing.assert_allclose(s['populations'], r['populations'], rtol=1e-10)
    expected = np.linalg.inv(row['triplet_rotation'])
    np.testing.assert_allclose(abs(s['duschinsky']), abs(expected), atol=2e-6)


@pytest.mark.parametrize('name', ['water-ht', 'tdhf-ht'])
def test_derivative_step_and_rigid_translation(name):
    row = CASES[name]
    results = []
    for step, shift in ((.01, 0.), (.005, .123)):
        mol, h, ma = inputs(row)
        mol.set_geom_(mol.atom_coords()+shift, unit='Bohr')
        mf = scf_driver(row, mol, gpu=False)
        coeff = mf.mo_coeff.copy()
        r = ph.run(mf, tda=row['tda'], hessian=h, mass=ma, grid=np.linspace(*row['grid']), ht_step=step,
                   gamma=row['gamma'], sigma=row['sigma'])
        np.testing.assert_array_equal(mf.mo_coeff, coeff)
        results.append(r)
    a, b = results
    np.testing.assert_allclose(a['sublevel_rates'], b['sublevel_rates'], rtol=2e-4)
    np.testing.assert_allclose(a['radiative_rate'], b['radiative_rate'], rtol=5e-5)


@pytest.mark.parametrize('change', [
    dict(e00=[1100., 2200.]), dict(e00=[1000., 1100., -1.]), dict(transition_dipole=MU[0]),
    dict(transition_dipole=MU*np.nan), dict(populations=[0., 0., 0.]), dict(populations=[1., -1., 1.]),
    dict(populations=[1., 1.]), dict(dipole_derivative=MU), dict(dipole_derivative=np.full((3, 1, 3), np.inf)),
    dict(backend='auto'), dict(measure='unknown'), dict(temperature=-1.), dict(grid=[1., 1.]), dict(gamma=0.),
])
def test_invalid_spectrum(change):
    base = dict(frequency=[850.], displacement=[.1], e00=20000., transition_dipole=MU, grid=GRID)
    with pytest.raises(ValueError):
        ph.spectrum(**dict(base, **change))


@pytest.mark.parametrize('change', [dict(adiabatic_energy=.3), dict(triplet_mol=True), dict(ht_step=-.01),
                                    dict(ht_step=.01, dipole_derivative=MU), dict(resolve_splitting=1)])
def test_invalid_electronic_options(change):
    with pytest.raises(ValueError):
        ph.from_td(None, None, grid=GRID, **change)
