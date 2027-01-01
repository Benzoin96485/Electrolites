"""Frequency-dependent harmonic Raman scattering and geometry diagnostics."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks import adc_df, adc_raman as bench, radc_cvs
from electrolites import adc_ee, adc_raman as ra, vibrations

X, Y, Z = np.eye(3)
L = (X+1j*Y)/np.sqrt(2.)
_WN = nist.HARTREE2WAVENUMBER


@pytest.fixture(scope='module')
def water():
    mf = bench.ap.molecule('water')[0]
    return mf, mf.Hessian().kernel()


@pytest.fixture(scope='module')
def raman(water):
    mf, hessian = water
    return ra.run(mf, hessian, laser_nm=[532., 488., 1900.], temperature=850., gamma_ev=.15)


@pytest.mark.parametrize('name', ['water', 'lih', 'frozen', 'h2'])
@pytest.mark.parametrize('fit', [False, True])
def test_explicit_displaced_sum(name, fit):
    row = bench.determinants(name, fit)
    assert row['residual'] < 1.e-10


def test_native_reprojection():
    rows = list(bench.native())
    assert len(rows) == 11 and sum(x['n'] for x in rows) == 39
    assert max(x['activity'] for x in rows) < 1.e-5


def test_thermal_factors_and_power(raman):
    r = raman
    s, a = r.stokes, r.anti_stokes
    assert r.backend == 'cpu' and r.metadata['hessian'] == 'supplied'
    assert r.metadata['geometries'] == 13
    assert r.metadata['min_overlap'] > .99
    assert r.metadata['correction'].shape == (2, 3, 3, 3, 3)
    assert np.linalg.norm(s.derivative.imag) > 1.e-4
    assert np.linalg.norm(s.activity[0]-s.activity[1]) > .1
    assert_allclose(s.derivative, a.derivative)
    assert_allclose(s.shift, -a.shift)
    x = 1.e7/s.laser_nm[:, None]
    photon = s.lines(angle_deg=90.)['cross_section']
    power = s.lines(angle_deg=90.)['power_cross_section']
    reverse = a.lines(angle_deg=90.)['cross_section']
    ratio = (x+s.shift)/(x-s.shift)
    inv_k = nist.PLANCK*nist.LIGHT_SPEED_SI*100./nist.BOLTZMANN
    population = np.exp(-s.shift*inv_k/850.)
    assert_allclose(reverse/photon, population*ratio**3)
    assert_allclose(power/photon, s.scattered_wn/x)
    expected = ((s.scattered_wn/_WN)**4*s.activity/
                (s.shift*(1.-population)))
    factor = nist.ALPHA**4*_WN/(2.*nist.AMU2AU*nist.BOHR**4*45.)
    assert_allclose(power, factor*expected, rtol=1.e-10, atol=0.)
    parallel = s.lines(polarization=(Z, Z), orientational_average=True)['cross_section']
    crossed = s.lines(polarization=(Z, X), orientational_average=True)['cross_section']
    assert_allclose(photon, parallel+crossed, atol=1.e-25)
    assert_allclose(crossed/parallel, s.depolarization, rtol=1.e-10, atol=1.e-12)


def test_complex_geometry_and_area(raman):
    s = raman.stokes
    p = (X+Z+1j*Y)/np.sqrt(3.)
    fixed = s.lines(polarization=(L, p))
    assert fixed['units'] == 'a0^2/sr'
    strength = abs(p.conj() @ s.transition @ L)**2
    expected = nist.ALPHA**4*(s.scattered_wn/_WN)**3*(1.e7/_WN/s.laser_nm[:, None])
    assert_allclose(fixed['cross_section'], expected*s.occupation*strength, rtol=1.e-12)
    grid = np.arange(-6000., 6000.1, .5)
    out = raman.spectrum(grid, fwhm=12.)
    for axis, field in [('photons', 'cross_section'), ('power', 'power_cross_section')]:
        y = out[axis]
        for sign, branch in [(1, s), (-1, raman.anti_stokes)]:
            use = grid*sign > 0.
            observed = np.trapezoid(y[:, use], x=grid[use], axis=1)
            assert_allclose(observed, branch.lines()[field].sum(axis=1), rtol=1.e-10, atol=0.)


def test_zero_temperature_threshold_and_isotope():
    mf, _ = bench.ap.molecule('h2')
    h = mf.Hessian().kernel()
    k = ra.run(mf, h, laser_nm=488., mass=[1., 1.], convention='static')
    threshold = 1.e7/k.frequency[0]
    r = ra.run(mf, h, laser_nm=[488., threshold*1.01], mass=[1., 1.], temperature=0.)
    assert not r.anti_stokes.lines()['cross_section'].any()
    assert r.stokes.lines()['cross_section'][1, 0] == 0.
    assert r.stokes.lines()['cross_section'][0, 0] > 0.
    assert np.all(r.stokes.occupation == 1.)
    d = ra.run(mf, h, laser_nm=488., mass=[2., 2.], convention='static')
    assert_allclose(d.frequency*np.sqrt(2.), k.frequency, rtol=1.e-11)
    assert_allclose(d.stokes.activity*2., k.stokes.activity, rtol=1.e-8)
    assert_allclose(abs(d.stokes.transition)*2.**.25, abs(k.stokes.transition), atol=1.e-8)


def test_centered_stencil_and_midpoint(water):
    mf, h = water
    opts = dict(laser_nm=[633., 355.], indices=[2, 0], gamma_ev=.07, convention='midpoint')
    a = ra.run(mf, h, step=.02, extrapolate=False, **opts)
    b = ra.run(mf, h, step=.01, extrapolate=False, **opts)
    r = ra.run(mf, h, step=.02, **opts)
    assert r.stokes.groups == ((2,), (0,)) and list(r.indices) == [2, 0]
    assert r.metadata['geometries'] == 9 and a.metadata['correction'] is None
    assert np.linalg.norm(r.stokes.derivative-r.anti_stokes.derivative) > .01
    for key in ('stokes', 'anti_stokes'):
        u, v, z = (getattr(p, key) for p in (a, b, r))
        expected = (1.e7/z.laser_nm[:, None]+z.scattered_wn)/(2.*_WN)
        assert_allclose(z.electronic_frequency, expected+.035j/nist.HARTREE2EV)
        assert_allclose(z.derivative, (4.*v.derivative-u.derivative)/3., atol=1.e-11)


def test_reused_cartesian_data(water):
    mf, h = water
    rng = np.random.default_rng(168)
    d = rng.normal(size=(3, 3, 3, 3))
    d = d+d.swapaxes(-1, -2)
    a = ra.project(mf.mol, h, d, laser_nm=[488., 532.])
    b = vibrations.raman_modes(mf.mol, h, d)
    assert_allclose(a.stokes.activity[0], b['activity'])
    assert_allclose(a.stokes.depolarization[1], b['depolarization'])
    p = ra.project(mf.mol, h, [d, 1j*d], laser_nm=[488., 532.], convention='incident')
    assert_allclose(p.stokes.activity, a.stokes.activity)
    assert_allclose(p.stokes.transition[1], 1j*a.stokes.transition[1])
    assert np.all(p.stokes.electronic_frequency.real > 0.)


def test_degenerate_mode_subspace(water, monkeypatch):
    mf, _ = water
    mass = mf.mol.atom_mass_list(isotope_avg=True)
    h = .02*np.diag(np.repeat(mass, 3))
    d = np.random.default_rng(379).normal(size=(3, 3, 3, 3))
    d = d+d.swapaxes(-1, -2)
    expected = ra.project(mf.mol, h, d, laser_nm=[488., 532.])
    assert expected.stokes.groups == ((0, 1, 2),)
    with pytest.raises(ValueError, match='every member'):
        ra.project(mf.mol, h, d, laser_nm=488., indices=[0, 2])
    q = -Rotation.from_rotvec([.3, .8, .5]).as_matrix()
    modes = np.einsum('ij,jab->iab', q, expected.modes)
    monkeypatch.setattr(vibrations, '_modes', lambda *args: (expected.frequency, modes))
    actual = ra.project(mf.mol, h, d, laser_nm=[488., 532.])
    a, b = actual.stokes, expected.stokes
    assert np.linalg.norm(a.activity-b.activity) > 1.
    assert_allclose(a.grouped_activity, b.grouped_activity)
    assert_allclose(a.grouped_depolarization, b.grouped_depolarization)
    for kw in (dict(angle_deg=45.), dict(polarization=(X, L))):
        assert_allclose(a.lines(**kw)['grouped'], b.lines(**kw)['grouped'], rtol=1.e-12, atol=0.)


def test_covariance_and_reference_copy(water):
    mf, h = water
    q = Rotation.from_rotvec([.16, -.4, .55]).as_matrix()
    xyz = mf.mol.atom_coords(unit='Angstrom') @ q.T
    rotated = radc_cvs.reference([(mf.mol.atom_symbol(i), p) for i, p in enumerate(xyz)])
    opts = dict(laser_nm=[555., 355.], gamma_ev=.05, indices=[0], frozen=1)
    a = ra.run(mf, h, **opts)
    b = ra.run(rotated, q @ h @ q.T, origin=[.3, -.5, .4], **opts)
    ref = q @ a.stokes.transition @ q.T
    assert min(abs(ref-b.stokes.transition).max(), abs(ref+b.stokes.transition).max()) < 1.e-7
    assert_allclose(a.stokes.activity, b.stokes.activity, atol=1.e-6)
    local = copy(mf)
    local.mo_coeff = mf.mo_coeff.copy()
    local.mo_coeff[:, ::2] *= -1.
    before, original = local.mo_coeff.copy(), local.mol.atom_coords()
    c = ra.run(local, h, origin='mass', **opts)
    assert_allclose(a.stokes.transition, c.stokes.transition, atol=1.e-9)
    assert np.array_equal(local.mo_coeff, before)
    assert np.array_equal(local.mol.atom_coords(), original)


def test_overlap_and_pole_crossing():
    mf, _ = bench.ap.molecule('h2')
    h = mf.Hessian().kernel()
    with pytest.raises(ValueError, match='overlap'):
        ra.run(mf, h, laser_nm=488., step=.05, min_overlap=.99999995)
    e = adc_ee.solve(mf, 1).E[0]
    laser = 1.e7/((e+.0001)*_WN)
    with pytest.raises(ValueError, match='pole crosses'):
        ra.run(mf, h, laser_nm=laser, step=.03)
    r = ra.run(mf, h, laser_nm=laser, gamma_ev=1., step=.005)
    assert r.metadata['residual'] < 1.e-9 and np.isfinite(r.stokes.transition).all()


def test_fits_and_freeze(water):
    mf, h = water
    fitted = scf.RHF(mf.mol).density_fit(auxbasis=adc_df.JK).run(conv_tol=1.e-13)
    before = fitted.with_df
    for fit in (True, False):
        r = ra.run(fitted, h, laser_nm=532., indices=[0], frozen=(0, 6),
                   auxbasis=adc_df.RI if fit else None)
        assert r.metadata['fitted'] is fit and r.metadata['frozen'] == (0, 6)
    assert before is fitted.with_df


@pytest.mark.parametrize('kwargs', [
    dict(laser_nm=0.), dict(laser_nm=1j), dict(laser_nm=[np.nan]), dict(temperature=-1),
    dict(indices=[]), dict(indices=[0, 0]), dict(indices=[0, 3]), dict(indices=[False]),
    dict(indices=0), dict(cutoff=-.1), dict(cutoff=2.e4), dict(step=False),
    dict(min_overlap=1.01), dict(extrapolate='yes'), dict(gamma_ev=-.01), dict(gamma_ev=.2,
    convention='static'), dict(degeneracy_tol=-1.), dict(convention='unknown')
])
def test_invalid(water, kwargs):
    mf, h = water
    with pytest.raises(ValueError):
        ra.run(mf, h, **dict(dict(laser_nm=488.), **kwargs))


def test_model_and_memory(water, raman):
    mf, h = water
    with pytest.raises(MemoryError, match='workspace'):
        ra.run(mf, h, laser_nm=488., max_memory=.001)
    with pytest.raises(TypeError, match='RHF'):
        ra.run(mf.to_uhf(), h, laser_nm=488.)
    with pytest.raises(ValueError, match='unstable'):
        ra.run(mf, -h, laser_nm=488.)
    for opts in (dict(polarization=(2*X, Z)), dict(angle_deg=180.1), dict(device='bad')):
        with pytest.raises(ValueError):
            raman.stokes.lines(**opts)
