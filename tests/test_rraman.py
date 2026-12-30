"""Check the resonant propagator independently of the ORCA spectral controls."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto
from pyscf.data import nist
from scipy.spatial.transform import Rotation
from scipy.special import wofz
from scipy.stats import poisson

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.rraman import DATA, compare, inputs, run
from electrolites import rraman as rr

CASES = json.loads(DATA.read_text())['cases']
WN = nist.HARTREE2WAVENUMBER


def _poles(frequency, k, laser, gamma, sigma):
    # Direct Franck-Condon sum. The equal-curvature intermediate states
    # have independent Poisson weights. Bound the omitted probability.
    energy = np.zeros(1)
    weight = np.ones(1)
    for f, s in zip(frequency, .5*k**2):
        levels = np.arange(int(poisson.isf(1e-15, s))+1)
        energy = np.add.outer(energy, f*levels).ravel()
        weight = np.outer(weight, poisson.pmf(levels, s)).ravel()
    assert abs(weight.sum()-1) < 3e-14

    def pole(offset):
        gap = energy[:, None]+offset-laser
        if sigma == 0:
            return weight @ (1/(gap-1j*gamma))
        return weight @ (1j*np.sqrt(np.pi/2)/sigma*wofz((1j*gamma-gap)/(np.sqrt(2.)*sigma)))

    d = k/np.sqrt(2.)
    base = pole(0.)
    one = [pole(f) for f in frequency]
    first = [x*(base-y) for x, y in zip(d, one)]
    second = [d[i]*d[j]*(base-one[i]-one[j]+pole(frequency[i]+frequency[j]))/np.sqrt(1.+(i == j))
              for i, j in zip(*np.triu_indices(len(d)))]
    return np.array(first+second).T*WN


@pytest.mark.parametrize('gamma,sigma', [(70., 0.), (0., 122.), (80., 190.)])
def test_direct_poles(gamma, sigma, spectral_backend):
    f = np.array([781., 1420.])
    k = np.array([.36, -1.31])
    laser = np.array([21000., 23842., 25420., 33800.])
    mu = np.array([-.5, .8, .4])
    r = rr.spectrum(f, k, 24000., mu, laser=laser, gamma=gamma, sigma=sigma, backend=spectral_backend)
    propagator = _poles(f, k, laser-24000., gamma, sigma)
    alpha = propagator[:, :, None, None]*np.outer(mu, mu)
    np.testing.assert_allclose(r['polarizability'], alpha, atol=1e-9, rtol=1e-10)
    mean = np.trace(alpha, axis1=-2, axis2=-1)/3.
    traceless = alpha-mean[:, :, None, None]*np.eye(3)
    expected = 45*abs(mean)**2+10.5*np.sum(abs(traceless)**2, axis=(-1, -2))
    np.testing.assert_allclose(r['activity'], expected, rtol=1e-9)
    np.testing.assert_allclose(r['intensity'], expected*((laser[:, None]-r['frequency'])/WN)**4,
                               rtol=1e-9)
    np.testing.assert_array_equal(r['band'], [[0, -1], [1, -1], [0, 0], [0, 1], [1, 1]])


def test_large_displacement_without_intermediate_cutoff():
    row = CASES['hof']
    f = np.array(row['mode_frequency'])
    k = np.array(row['displacement'])
    assert .5*k @ k > 25
    laser = np.array(row['laser'])
    r = rr.spectrum(f, k, row['e00'], [1, 0, 0], laser=laser, gamma=600, sigma=0)
    expected = _poles(f, k, laser-row['e00'], 600, 0)
    np.testing.assert_allclose(r['polarizability'][:, :, 0, 0], expected, atol=2e-10)


def _hermite(x, count):
    # Normalized Hermite polynomials for an explicit coordinate-space integral.
    h = [np.ones_like(x), np.sqrt(2.)*x]
    for n in range(2, count):
        h.append(np.sqrt(2./n)*x*h[-1]-np.sqrt(1.-1./n)*h[-2])
    return np.array(h)


def test_two_surface_coordinate_integral():
    # Independently integrate products of oscillator wavefunctions on a
    # 2D Gauss-Hermite grid. Sum intermediate poles through 30 quanta per mode.
    f = np.array([975., 1500.])
    fe = np.array([1190., 1320.])
    rot = np.array([[.8, -.6], [.6, .8]])
    k = np.array([.63, -.87])
    laser = np.array([26500., 28490.])
    r = rr.spectrum(f, k, 26000., [1., 0., 0.], laser=laser, gamma=200., sigma=0.,
                    excited_frequency=fe, duschinsky=rot)
    x, weights = np.polynomial.hermite.hermgauss(54)
    e = np.array(np.meshgrid(x, x, indexing='ij')).reshape(2, -1)
    scale = rot*np.sqrt(f[:, None]/fe)
    g = scale @ e+k[:, None]
    jacobian = np.sqrt(abs(np.linalg.det(scale)))
    fac = np.outer(weights, weights).ravel()*jacobian/np.pi*np.exp(.5*(e**2-g**2).sum(axis=0))
    final = np.array([np.ones_like(g[0]), np.sqrt(2.)*g[0], np.sqrt(2.)*g[1],
                      (2*g[0]**2-1)/np.sqrt(2.), 2*g[0]*g[1], (2*g[1]**2-1)/np.sqrt(2.)])
    h = _hermite(x, 31)
    fc = h @ (final*fac).reshape(6, len(x), len(x)) @ h.T
    assert abs(np.sum(fc[0]**2)-1) < 1e-12
    energy = 26000.+np.add.outer(np.arange(31)*fe[0], np.arange(31)*fe[1])
    poles = WN/(energy-laser[:, None, None]-200j)
    alpha = np.einsum('lij,fij,ij->lf', poles, fc[1:], fc[0])
    np.testing.assert_allclose(r['polarizability'][:, :, 0, 0], alpha, atol=1e-9, rtol=1e-10)


def test_parallel_limit_mode_phases_and_final_state_order():
    f, k, mu = [900., 1850.], [.32, -.57], [0., 1., 0.]
    a = rr.spectrum(f, k, 20000., mu)
    b = rr.spectrum(f, k, 20000., mu, excited_frequency=f, duschinsky=np.diag([-1., 1.]))
    np.testing.assert_allclose(a['polarizability'], b['polarizability'], atol=1e-10)
    c = rr.spectrum(f, [-.32, -.57], 20000., [1., 0., 0.], order=1, laser=20000.)
    np.testing.assert_allclose(c['activity'], a['activity'][:, :2])
    assert c['band'].shape == (2, 2)
    dark = rr.spectrum(f, [0., 0.], 20000., mu)
    assert not np.any(dark['activity'])
    squeeze = rr.spectrum(f, [0., 0.], 20000., mu, excited_frequency=[1050., 1850.])
    assert squeeze['activity'][0, 2] > 0.
    np.testing.assert_allclose(squeeze['activity'][0, [0, 1, 3, 4]], 0., atol=1e-16)


def test_project_gradient_and_remove_rigid_motion():
    mol = gto.M(atom='H 0 0 0; H 0 0 .741', basis='sto-3g', verbose=0)
    axis = np.array([0., 0., 1., 0., 0., -1.])
    h = .3*np.outer(axis, axis)
    grad = .02*axis.reshape(2, 3)+np.array([.001, -.002, .003])
    r = rr.vertical_gradient(mol, h, .23, grad, [0., 1., 0.], mass=[1., 1.], laser=5000)
    np.testing.assert_allclose(r['reorganization_energy'], .02**2/.6*WN, rtol=5e-7)
    assert r['frequency'][0] < 5000 < r['frequency'][1]
    assert r['activity'][0, 1] > 0. and r['intensity'][0, 1] == 0.
    assert r['intensity'][0, 0] > 0.
    with pytest.raises(ValueError, match='unstable'):
        rr.vertical_gradient(mol, -h, .23, grad, [1., 0., 0.])
    with pytest.raises(ValueError, match='no modes'):
        rr.vertical_gradient(mol, h, .23, grad, [1., 0., 0.], cutoff=9999)


def test_original_band_indices_with_cutoff():
    mol, h, ma = inputs(CASES['h2o'])
    r = rr.vertical_gradient(mol, h, .3, np.zeros((3, 3)), [1., 0., 0.], mass=ma, cutoff=2000)
    np.testing.assert_array_equal(r['mode_index'], [1, 2])
    np.testing.assert_array_equal(r['band'], [[1, -1], [2, -1], [1, 1], [1, 2], [2, 2]])


@pytest.mark.parametrize('name', ['flat', 'mixj'])
def test_adiabatic_hessians_and_frame_invariance(name):
    case = CASES[name]
    ref = run(case, electronic=True)
    error = compare(case, ref)
    assert max(error['mixing'], error['displacement']) < 6e-7
    assert error['e00'] < .004
    assert error['profile'] < 4e-6
    mol, h, ma = inputs(case)
    excited, he, _ = inputs(case['es'])
    rot = Rotation.from_rotvec([.33, .61, -.73]).as_matrix()
    excited.set_geom_(excited.atom_coords() @ rot + [3., -1., 4.], unit='Bohr')
    transform = np.kron(np.eye(mol.natm), rot)
    result = rr.adiabatic_hessians(mol, h, excited, transform.T @ he @ transform,
                                    case['adiabatic_cm']/WN, case['transition_dipole'],
                                    laser=case['laser'], mass=ma, gamma=600., sigma=0.)
    np.testing.assert_allclose(np.linalg.det(result['rotation']), 1., atol=1e-12)
    np.testing.assert_allclose(result['activity'], ref['activity'], atol=1e-8, rtol=1e-9)
    with pytest.raises(ValueError, match='same number'):
        rr.adiabatic_hessians(mol, -h, excited, he, .3, [1., 0., 0.])
    with pytest.raises(ValueError, match='same atoms'):
        rr.adiabatic_hessians(mol, h, inputs(CASES['nh2'])[0], he, .3, [1., 0., 0.])


@pytest.mark.parametrize('options', [
    dict(order=True), dict(order=3), dict(gamma=0., sigma=0.), dict(gamma=-1.),
    dict(sigma=np.nan), dict(laser=[]), dict(laser=[20000., -5.]), dict(laser=[[2.]]),
    dict(excited_frequency=[1., 2.]), dict(duschinsky=[[0.]]), dict(duschinsky=[1.]),
])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        rr.spectrum([1000.], [.2], 18000., [1., 0., 0.], **options)


def test_state_checks():
    td = SimpleNamespace(e=[.2], xy=[None], converged=[False])
    for state in (0, -1, True, 1.1, 2):
        with pytest.raises(ValueError):
            rr.resonance_raman(td, state)
    with pytest.raises(ValueError, match='converge'):
        rr.resonance_raman(td)
    repeated = SimpleNamespace(e=[.2, .2], xy=[None, None], converged=[True, True])
    with pytest.raises(NotImplementedError, match='degenerate'):
        rr.resonance_raman(repeated)


def test_line_broadening_is_independent_of_electronic_width():
    r = rr.spectrum([800.], [.8], 20000., [1., 0., 0.], laser=[19000., 21000.], order=1)
    grid = np.linspace(700., 900., 2001)
    lorentz = rr.profile(r, grid)
    np.testing.assert_allclose(lorentz[:, 1000], r['activity'][:, 0]/(5*np.pi))
    np.testing.assert_allclose(lorentz[:, 1050], .5*lorentz[:, 1000])
    gaussian = rr.profile(r, grid, gamma=0, sigma=8., intensity=True)
    np.testing.assert_allclose(gaussian.sum(axis=1)*.1, r['intensity'][:, 0])
    voigt = rr.profile(r, grid, gamma=5., sigma=3.)
    assert np.all(voigt[:, 1000] < lorentz[:, 1000])
    for bad in ([], [3., 3.], [np.nan]):
        with pytest.raises(ValueError):
            rr.profile(r, bad)


@pytest.mark.parametrize('name', sorted(CASES))
def test_orca_modes(name, spectral_backend):
    case = CASES[name]
    error = compare(case, run(case, spectral_backend=spectral_backend))
    assert error['shape'] < (.012 if case['warning'] else .007)
    assert error['excitation'] < (.012 if case['warning'] else .005)
    if 'scale' in error:
        assert error['scale'] < .014


@pytest.mark.parametrize('name', ['h2', 'h2o', 'nh2', 'tdhf', 'utdhf', 'root3', 'tddft'])
def test_electronic_driver(name):
    case = CASES[name]
    r = run(case, electronic=True, native=name in ('h2', 'nh2', 'tdhf'))
    assert r['backend'] == 'cpu'
    error = compare(case, r)
    assert error['frequency'] < .002
    assert max(error['e00'], error['relaxation']) < 2.4
    assert error['profile'] < .0042
