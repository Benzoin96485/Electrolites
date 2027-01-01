"""Two time orders, explicit sums, phase space and symmetries."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from pyscf.data.nist import ALPHA, HARTREE2EV
from scipy.spatial.transform import Rotation

from benchmarks import adc_df, adc_light_scattering as bench, adc_polarizability as ref
from electrolites import adc_ee, adc_light_scattering as light, adc_polarizability as ap

X, Y, Z = np.eye(3)
L = (X+1j*Y)/np.sqrt(2.)


@pytest.fixture(scope='module')
def water():
    return adc_ee.solve(ref.molecule('water')[0], 5)


@pytest.fixture(scope='module')
def scattering(water):
    return light.analyze(water, [32., 26., 28.], gamma_ev=.33)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('name', bench.tpa.CASES)
def test_determinant_sum(name, fit):
    r = bench.determinants(name, fit)
    assert r['residual'] < 1.e-10 and r['error'] < 1.e-8


@pytest.mark.parametrize('gamma', [0., .1])
@pytest.mark.parametrize('fit', [False, True])
def test_rayleigh_without_roots_or_excited_densities(monkeypatch, gamma, fit):
    mf, frozen = ref.molecule('frozen')
    opts = dict(frozen=frozen, auxbasis=adc_df.RI if fit else None)
    x = np.array([3., 1.5, 3.])
    z = (x+.5j*gamma)/HARTREE2EV
    adc = adc_ee.solve(mf, 1, **opts)

    def forbidden(*args, **kw):
        raise AssertionError('unexpected roots or expanded response vectors')

    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    t = light.analyze(adc, x, gamma_ev=gamma)
    monkeypatch.setattr(light.tpa, '_recover', forbidden)
    r = light.rayleigh(mf, x, gamma_ev=gamma, batch_size=1, **opts)
    assert r.backend == 'cpu' and r.final_groups == ((-1,),)
    assert r.metadata['shifts'] == 4 and r.final_residual.size == 0
    a = ap.run(mf, z, **opts)
    assert_allclose(t.forward[:, :1], r.forward, atol=1.e-13)
    assert_allclose(r.positive[:, 0], a.positive, atol=1.e-12)
    assert_allclose(r.negative[:, 0], a.negative, atol=1.e-12)
    assert_allclose(r.tensor[:, 0], a.tensor, atol=1.e-12)
    expected = 8.*np.pi/9.*(ALPHA*z.real)**4*(abs(a.tensor)**2).sum(axis=(1, 2))
    lines = r.lines()
    assert lines['elastic'] and lines['units'] == 'a0^2'
    assert_allclose(lines['cross_section'][:, 0], expected, atol=1.e-22)
    assert_allclose(r.spectrum([0.], fwhm_ev=.2)['total'][:, 0], expected/(.1*np.pi))
    with pytest.raises(ValueError, match='elastic scattering'):
        r.lines(elastic=False)
    rwa = light.rayleigh(mf, x, gamma_ev=gamma, rotating_wave=True, **opts)
    assert rwa.metadata['shifts'] == 2 and rwa.reverse is None
    assert_allclose(rwa.tensor, r.forward, atol=1.e-13)


def test_ordering_sign_and_closed_channels(water):
    x = np.array([28., water.E[0]*HARTREE2EV, 1., 28.])
    opts = dict(indices=[4, 0], gamma_ev=.024, batch_size=1, block_size=1)
    r = light.analyze(water, x, **opts)
    assert r.final_groups == ((-1,), (4,), (0,))
    assert list(r.final) == [-1, 4, 0]
    assert r.residual.shape == (4, 3, 2) and r.metadata['shifts'] == 8
    assert r.metadata['rank_check']['complete']
    assert_allclose(r.emission_ev[1, 2], 0.)
    for value in (r.tensor, r.forward, r.reverse, r.permanent, r.residual):
        assert np.all(value[r.emission_ev <= 0.] == 0.)
        assert_allclose(value[0], value[-1])
    assert np.linalg.norm(r.tensor.imag) > .1
    assert np.linalg.norm(r.tensor-r.tensor.swapaxes(2, 3)) > .1
    assert_allclose(r.forward+r.reverse, r.tensor, atol=1.e-12)
    assert not np.any(r.lines()['cross_section'][1:3])
    assert not np.any(r.spectrum([.2, 2.], fwhm_ev=.2)['total'][1:3])
    rwa = light.analyze(water, x, rotating_wave=True, **opts)
    assert rwa.metadata['shifts'] == 3 and rwa.residual.shape == (4, 3, 1)
    assert rwa.rotating_wave and not r.rotating_wave
    assert_allclose(rwa.tensor, r.forward, atol=1.e-12)
    assert np.linalg.norm(r.forward-r.positive) > 1.
    assert np.linalg.norm(r.tensor-rwa.tensor) > 1.


def test_single_ion_origin_and_reference_terms():
    mol = gto.M(atom='He 0 0 0; H 0 0 .77', charge=1, basis='sto-3g', verbose=0)
    adc = adc_ee.solve(scf.RHF(mol).run(conv_tol=1.e-12), 1)
    shift = np.array([1.2, -.6, 1.66])
    x = adc.E[0]*HARTREE2EV+2.
    r = light.analyze(adc, x, gamma_ev=.3, origin=np.zeros(3))
    t = light.analyze(adc, x, gamma_ev=.3, origin=shift)
    assert_allclose(t.dipole[0]-r.dipole[0], -shift, atol=1.e-12)
    assert_allclose(t.tensor, r.tensor, atol=1.e-12)
    assert_allclose(t.positive, r.positive, atol=1.e-12)
    assert np.linalg.norm(t.forward-r.forward) > 1.
    z = (x+.15j)/HARTREE2EV
    p, f = t.dipole
    ref = -np.outer(f, p)/z-np.outer(p, f)/(z-adc.E[0])
    assert_allclose(t.forward[0, 1], t.positive[0, 1]+ref, atol=1.e-12)
    assert_allclose(t.reverse[0, 1], t.negative[0, 1]-ref, atol=1.e-12)
    assert_allclose(t.permanent[0, 0], -np.outer(p, p)/z, atol=1.e-12)


def test_inversion_and_dark_intermediate_pole():
    mf, _ = ref.molecule('h2')
    a = adc_ee.solve(mf, 2)
    x = HARTREE2EV*a.E
    assert a.P[0] > .1 and a.P[1] < 1.e-20
    r = light.analyze(a, x[1]+1., gamma_ev=0.)
    assert r.lines()['strength'][0, 0] < 1.e-21
    assert r.lines()['strength'][0, 1] > .1
    for w, kind in zip(x, ['ADC root', 'doubles pole'], strict=True):
        with pytest.raises(ValueError, match=kind):
            light.rayleigh(mf, w, gamma_ev=0.)
    damped = light.rayleigh(mf, x, gamma_ev=.01)
    assert damped.lines()['strength'][0, 0] > 1.e5
    other = ref.radc_cvs.reference(ref.H2, '6-31g')
    dark = adc_ee.solve(other, 2)
    assert dark.P[1] < 1.e-20
    with pytest.raises(ValueError, match='ADC root'):
        light.rayleigh(other, dark.E[1]*HARTREE2EV, gamma_ev=0.)


def test_degenerate_sign_and_rotation():
    mf, _ = ref.molecule('lih')
    adc = adc_ee.solve(mf, 2)
    x = np.array([14., 15.])
    r = light.analyze(adc, x, gamma_ev=.1)
    assert r.final_groups == ((-1,), (0,), (1, 2))
    assert r.metadata['shifts'] == 8
    u = copy(adc)
    u._adc_es = copy(adc._adc_es)
    q = np.array([[.6, .8], [.8, -.6]])
    u.U = u._adc_es.U = adc.U.copy()
    u.U[:, 0] *= -1.
    u.U[:, 1:] = adc.U[:, 1:] @ q
    s = light.analyze(u, x, gamma_ev=.1)
    for a, b in ((r.tensor, s.tensor), (r.forward, s.forward), (r.reverse, s.reverse)):
        assert_allclose(b[:, 1], -a[:, 1], atol=1.e-11)
        assert_allclose(b[:, 2:], np.einsum('ji,njkl->nikl', q, a[:, 2:]), atol=1.e-11)
    for opts in (dict(polarization=(X, L)), dict(angle_deg=45., elastic=True)):
        assert_allclose(s.lines(**opts)['grouped'], r.lines(**opts)['grouped'], atol=1.e-20)
    with pytest.raises(ValueError, match='degenerate'):
        light.analyze(adc, x, [1], gamma_ev=.1)
    with pytest.raises(ValueError, match='constant'):
        r.spectrum([1.], fwhm_ev=[.1, .1, .2])
    u.U[:, [0, 1]] = u.U[:, [1, 0]]
    with pytest.raises(ValueError, match='final-state residual'):
        light.analyze(u, x, gamma_ev=.1)


def _powder(t, incoming, outgoing):
    phi = 2*np.pi*np.arange(9)/9.
    cos, w = np.polynomial.legendre.leggauss(5)
    grid = np.array(np.meshgrid(phi, np.arccos(cos), phi, indexing='ij'))
    u = Rotation.from_euler('ZYZ', grid.reshape(3, -1).T).as_matrix()
    a = np.einsum('ra,ifab,rb->ifr', u @ outgoing.conj(), t, u @ incoming)
    return (abs(a)**2).reshape(*a.shape[:2], 9, len(w), 9).mean(axis=(2, 4)) @ (w/2.)


@pytest.mark.parametrize('p,q', [(X, Z), (L, L), (L, L.conj()),
                                   ((X+1j*Z)/np.sqrt(2.), (X+Y+1j*Z)/np.sqrt(3.))])
def test_polarizations(scattering, p, q):
    r = scattering
    t = r.tensor[:, 1:]
    fixed = r.lines(polarization=(p, q))
    powder = r.lines(polarization=(p, q), orientational_average=True)
    assert fixed['units'] == powder['units'] == 'a0^2/sr'
    assert_allclose(fixed['strength'], abs(q.conj() @ t @ p)**2, atol=1.e-13)
    assert_allclose(powder['strength'], _powder(t, p, q), atol=1.e-13)


def test_integrate_directions(scattering):
    r = scattering
    cos, w = np.polynomial.legendre.leggauss(5)
    total = np.zeros(r.tensor.shape[:2])
    for c, weight in zip(cos, w, strict=True):
        a = r.lines(angle_deg=np.rad2deg(np.arccos(c)), elastic=True)
        # The incident polarization is Z, the detector is in the XZ plane.
        ref = _powder(r.tensor, Z, Y)+_powder(r.tensor, Z, c*X-np.sqrt(1-c*c)*Z)
        assert_allclose(a['strength'], ref, atol=1.e-12)
        total += 2.*np.pi*weight*a['cross_section']
    assert_allclose(total, r.lines(elastic=True)['cross_section'], atol=1.e-21)


def test_lorentz_phase_space(scattering):
    r = scattering
    widths = np.linspace(.05, .25, len(r.final))
    x = r.incident_ev
    y = np.array([0., 1., 11., 15., 27., 34.])
    opts = dict(fwhm_ev=widths, elastic=True, polarization=(Z, L))
    a = r.spectrum(y, **opts)
    assert a['units'] == 'a0^2/sr/eV'
    b = r.spectrum(emission_ev=x[0]-y[:4], **opts)
    assert_allclose(b['total'][0], a['total'][0, :4], atol=1.e-21)
    profile = (widths/(2.*np.pi))/((y[:, None]-r.final_ev)**2+(.5*widths)**2)
    power = abs(L.conj() @ r.tensor @ Z)**2 @ profile.T
    expected = power*ALPHA**4*(x[:, None]/HARTREE2EV)*np.maximum(
        (x[:, None]-y)/HARTREE2EV, 0.)**3
    assert_allclose(a['total'], expected, atol=1.e-21)
    assert a['total'][1, -2] == 0. and a['total'][0, -2] > 0.


@pytest.mark.parametrize('bad', [
    dict(gamma_ev=False), dict(gamma_ev=-.1), dict(gamma_ev=1j), dict(gamma_ev=np.nan),
    dict(incident_ev=[]), dict(incident_ev=[0.]), dict(incident_ev=.01j),
    dict(incident_ev=True), dict(incident_ev=[[1.]]), dict(incident_ev=[np.inf]),
    dict(indices=[]), dict(indices=[-1]), dict(indices=[0, 0]), dict(rotating_wave='yes'),
    dict(origin=np.ones(3, complex)), dict(origin=[0., 1., np.inf]), dict(max_memory=-1.)
])
def test_arguments(water, bad):
    opts = dict(incident_ev=10., gamma_ev=.1)
    with pytest.raises((ValueError, TypeError)):
        light.analyze(water, **dict(opts, **bad))


def test_model_and_output_checks(water, scattering):
    with pytest.raises(MemoryError, match='workspace'):
        light.analyze(water, np.ones(500), gamma_ev=.1, max_memory=1.)
    with pytest.raises(TypeError, match='restricted'):
        light.analyze(adc_ee.solve(water._scf.to_uhf(), 2), 30., gamma_ev=.1)
    with pytest.raises(NotImplementedError, match='valence'):
        light.analyze(adc_ee.solve(water._scf, 2, ncvs=1), 30., gamma_ev=.1)
    for kw in (dict(elastic='yes'), dict(device='other'), dict(polarization=(X, 2*Z)),
               dict(angle_deg=-1.), dict(angle_deg=0., polarization=(X, Y))):
        with pytest.raises(ValueError):
            scattering.lines(**kw)
