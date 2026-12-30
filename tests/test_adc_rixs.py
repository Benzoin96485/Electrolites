"""Resonant ADC(2) photon scattering on the host."""
from copy import copy
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data.nist import ALPHA, HARTREE2EV
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.adc_core_valence import reference, valence
from benchmarks.adc_ops import solver
from benchmarks.radc_cvs import reference as rhf
from electrolites import adc_ops, adc_rixs


def model(ce, ve, absorption, emission, *, cg=None, vg=None):
    """Small exact scattering models, energies in eV."""
    return dict(core_energy=np.asarray(ce)/HARTREE2EV, valence_energy=np.asarray(ve)/HARTREE2EV,
                core_indices=np.arange(len(ce)), valence_indices=np.arange(len(ve)),
                core_groups=cg or tuple((i,) for i in range(len(ce))),
                valence_groups=vg or tuple((j,) for j in range(len(ve))),
                absorption=np.asarray(absorption, complex), emission=np.asarray(emission, complex),
                backend='cpu')


def test_one_pole_elastic_and_energy_conservation():
    e = np.array([1., 0., 0.])
    sample = model([500.], [11.], [e], [[2*e]])
    opts = dict(gamma_ev=.4, elastic=True)
    x = np.array([499.8, 500., 500.2])
    amp = adc_rixs.amplitudes(sample, x, **opts)
    assert amp['final'].tolist() == [-1, 0]
    assert_allclose(amp['final_ev'], [0., 11.])
    f = HARTREE2EV/(500.-x-.2j)
    assert_allclose(amp['tensor'][:, :, 0, 0], f[:, None]*[1., 2.], atol=1.e-11)
    assert_allclose(abs(f)**2/abs(f[1])**2, [.5, 1., .5])
    widths = [.25, .75]
    loss = np.array([-1., 0., .125, 10., 11., 11.375, 450., 500., 505.])
    spec = adc_rixs.spectrum(sample, x, loss, fwhm_ev=widths, **opts)
    lorentz = sum(b*w/(2*np.pi)/((loss-center)**2+(w/2)**2)
                  for w, center, b in zip(widths, [0., 11.], [1., 4.], strict=True))
    photon = (ALPHA/HARTREE2EV)**4*x[:, None]*np.maximum(x[:, None]-loss, 0.)**3
    expected = photon*(8*np.pi/9)*abs(f[:, None])**2*lorentz
    assert spec['units'] == 'a0^2/eV'
    assert_allclose(spec['total'], expected, rtol=1.e-12, atol=0.)
    assert_allclose(spec['direct'], expected, rtol=1.e-12, atol=0.)
    assert_allclose(spec['interference'], 0., atol=1.e-12)
    fixed = adc_rixs.spectrum(sample, x, loss, fwhm_ev=widths, polarization=(e, e), **opts)
    assert fixed['units'] == 'a0^2/sr/eV'
    assert_allclose(fixed['total'], expected/(8*np.pi/9), rtol=1.e-12, atol=0.)
    assert fixed['total'][1, -2] == 0.
    for i, inc in enumerate(x):
        y = inc-loss[:-2]
        emission = adc_rixs.spectrum(sample, [inc], emission_ev=y, fwhm_ev=widths, **opts)
        assert_allclose(emission['total'][0], expected[i, :-2], rtol=1.e-12, atol=0.)


def test_coherent_poles_and_destructive_interference():
    e = np.array([1., 0., 0.])
    sample = model([49., 51.], [7.], [e, e], [[e, e]])
    x = np.array([48., 50., 52.])
    y = np.array([6., 7., 8.])
    opts = dict(gamma_ev=.5, fwhm_ev=.6)
    a = adc_rixs.spectrum(sample, x, y, **opts)
    assert a['interference'][1, 1] < 0 < a['interference'][0, 1]
    # Exactly midway between two poles with equal residues.
    assert_allclose(a['total'][1]/a['direct'][1], 2*.25**2/(1.+.25**2))
    sample['emission'][0, 1] *= -1.
    b = adc_rixs.spectrum(sample, x, y, **opts)
    assert_allclose(a['direct'], b['direct'])
    assert_allclose(a['interference'], -b['interference'])
    # Independent complex rephasing of *both* legs leaves the tensors intact.
    phase = np.exp(1j*np.array([.7, -1.4]))
    sample['absorption'] *= phase.conj()[:, None]
    sample['emission'] *= phase[None, :, None]
    c = adc_rixs.spectrum(sample, x, y, **opts)
    assert_allclose(c['total'], b['total'], rtol=1.e-13)


def test_complex_rotations_and_repeated_poles():
    rng = np.random.default_rng(33)

    def rand(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    a, b = rand((3, 3)), rand((2, 3, 3))
    sample = model([21., 21., 31.], [5., 5.], a, b, cg=((0, 1), (2,)), vg=((0, 1),))
    u = np.eye(3, dtype=complex)
    u[:2, :2] = np.linalg.qr(rand((2, 2)))[0]
    v = np.linalg.qr(rand((2, 2)))[0]
    other = dict(sample, absorption=u.conj().T @ a,
                 emission=np.einsum('ik,ijx,jl->klx', v.conj(), b, u))
    x, y = np.arange(18., 34.), np.linspace(-1., 6., 53)
    widths = dict(gamma_ev=[.45, .45, 1.], elastic=True)
    f = adc_rixs.amplitudes(sample, x, **widths)['tensor']
    g = adc_rixs.amplitudes(other, x, **widths)['tensor']
    assert_allclose(f[:, 0], g[:, 0], atol=2.e-12)
    assert_allclose(np.einsum('ij,qixy->qjxy', v.conj(), f[:, 1:]), g[:, 1:], atol=2.e-12)
    pol = rand((2, 3))
    pol /= np.linalg.norm(pol, axis=1)[:, None]
    for p, average in [(None, False), (pol, False), (pol, True)]:
        opts = dict(polarization=p, orientational_average=average, fwhm_ev=[.1, .4, .4], **widths)
        m = adc_rixs.spectrum(sample, x, y, block_size=1, **opts)
        n = adc_rixs.spectrum(other, x, y, block_size=4, **opts)
        for key in ('total', 'direct', 'interference'):
            assert_allclose(m[key], n[key], rtol=1.e-12, atol=1.e-15)
    for option, values in [('fwhm_ev', [.1, .3, .2]), ('gamma_ev', [.4, .5, .5])]:
        with pytest.raises(ValueError, match='constant'):
            adc_rixs.spectrum(sample, x, y, **dict(opts, **{option: values}))


def test_circular_analyzer_and_powder_quadrature():
    # Two circular measurements distinguish conjugating the outgoing analyzer.
    a = np.array([1., 1j, 0.])/np.sqrt(2.)
    sample = model([49.], [5.], [a.conj()], [[a]])
    opts = dict(gamma_ev=1., fwhm_ev=.1)

    def measure(ei, eo, avg=False):
        x = adc_rixs.spectrum(sample, [49.], [5.], polarization=(ei, eo),
                              orientational_average=avg, **opts)
        return x['total'][0, 0]

    value = measure(a, a)
    assert value > 0.
    assert abs(measure(a, a.conj())) < value*1.e-27
    # Independent normalized Haar integral in ZYZ Euler angles.
    az = np.arange(7)*2*np.pi/7
    x, w = np.polynomial.legendre.leggauss(5)
    angles = np.stack(np.meshgrid(az, np.arccos(x), az, indexing='ij'), axis=-1)
    rot = Rotation.from_euler('ZYZ', angles.reshape(-1, 3)).as_matrix()
    lab = rot @ a
    for eo in (a, a.conj(), np.array([0., 0., 1.])):
        s = abs((lab @ eo.conj())*(lab.conj() @ a))**2
        average = .5*w @ s.reshape(7, 5, 7).mean(axis=(0, 2))
        assert_allclose(measure(a, eo, True)/value, average, rtol=2.e-13)
    integrated = adc_rixs.spectrum(sample, [49.], [5.], **opts)
    assert_allclose(integrated['total'], (8*np.pi/3)*sum(measure(a, z, True) for z in np.eye(3)))


@pytest.fixture(scope='module', params=[0, 1], ids=['RHF', 'UHF'])
def sample(request):
    a = valence(reference(request.param), tuple(range(7)))
    b = adc_ops.core_states(a, ((0, 1), (0, 1)) if request.param else (0, 1))
    return a, b


def test_electronic_phases_and_signs(sample):
    from benchmarks.adc_rixs import checks, determinant_reference
    a, b = sample
    r = adc_rixs.analyze(a, b)
    ref = determinant_reference(a._scf, r, (2, 3, 4, 5, 6))
    delta = checks(r, ref)
    assert max(delta.values()) < 1.e-6, delta
    assert r['backend'] == 'cpu'
    mixed = adc_ops.core_valence(a, b, 'all')
    i, j = mixed['initial'], mixed['final']
    assert_allclose(mixed['dipole'], r['emission'][i, j], atol=2.e-13)
    # Changing only the intermediate eigenvector sign must cancel.
    es = copy(b._adc_es)
    es.U = es.U.copy()
    es.U[:, 1] *= -1
    other = adc_rixs.analyze(a, replace(b, _adc_es=es), origin=(1.2, -.6, .9))
    signs = np.array([1., -1., 1.])[:, None]
    for name in ('spin_absorption', 'spin_emission'):
        assert_allclose(other[name], signs*r[name], rtol=0., atol=2.e-13)
        if r['restricted']:
            assert_allclose(r[name][0], r[name][1], atol=2.e-13)
    opts = dict(gamma_ev=.45, elastic=True)
    x = r['core_energy']*HARTREE2EV
    f = adc_rixs.amplitudes(r, x, **opts)['tensor']
    assert_allclose(adc_rixs.amplitudes(other, x, **opts)['tensor'], f, atol=2.e-12)
    # Apply independent signs to active and inactive core-solver orbitals.
    mf = copy(a._scf)
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[..., ::2] *= -1.
    if not r['restricted']:
        mf.mo_coeff[1, :, 1::3] *= -1.
    c = adc_ops.core_states(valence(mf, tuple(range(7))), b.core_orbitals)
    shifted = adc_rixs.analyze(a, c)
    assert_allclose(adc_rixs.amplitudes(shifted, x, **opts)['tensor'], f, atol=2.e-9)
    selected = adc_rixs.analyze(a, b, core_indices=[2, 0], valence_indices=[2, 1])
    assert_allclose(selected['emission'], r['emission'][[2, 1]][:, [2, 0]], atol=1.e-13)
    assert_allclose(selected['absorption'], r['absorption'][[2, 0]], atol=1.e-13)


def test_complete_physical_multiplets():
    a = solver(rhf('Li 0 0 0; H 0 0 1.6'), 4, frozen=(0,))
    b = adc_ops.core_states(a, (0,), 4)
    result = adc_rixs.analyze(a, b)
    assert (1, 2) in result['core_groups'] and (1, 2) in result['valence_groups']
    for option in ('valence_indices', 'core_indices'):
        with pytest.raises(ValueError, match='degenerate'):
            adc_rixs.analyze(a, b, **{option: [2]})
    with pytest.raises(ValueError, match='incomplete'):
        adc_rixs.analyze(a, adc_ops.core_states(a, (0,), 2))
    core = copy(b._adc_es)
    core.U = core.U.copy()
    for es, angle in [(a._adc_es, .59), (core, -.27)]:
        q = np.cos(angle)
        s = np.sin(angle)
        cols = es.U[:, [1, 2]]
        no, nv = es._nocc, es._nvir
        d = cols[no*nv:].reshape(no, no, nv, nv, 2)
        gram = cols.T @ cols-.5*np.einsum('ijabk,ijbal->kl', d, d)
        es.U[:, [1, 2]] = cols @ np.linalg.inv(np.linalg.cholesky(gram).T) @ [[q, -s], [s, q]]
    a._adc_es.P, a._adc_es.X = a._adc_es.get_properties(4)
    other = adc_rixs.analyze(a, replace(b, _adc_es=core))
    opts = dict(gamma_ev=[.12, .13, .13, .14], fwhm_ev=.4, elastic=True,
                polarization=([1, 0, 0], np.array([1., 0., 1.])/np.sqrt(2.)))
    x = result['core_energy']*HARTREE2EV
    y = np.linspace(-1., 15., 301)
    old = adc_rixs.spectrum(result, x, y, **opts)
    new = adc_rixs.spectrum(other, x, y, **opts)
    assert np.max(old['total']) > 0.
    for key in ('total', 'direct', 'interference'):
        assert_allclose(new[key], old[key], atol=1.e-12*old['total'].max(), rtol=1.e-11)


def test_spin_spaces_and_guards(sample):
    a, b = sample
    for selection in ([], [1, 1], [1, 0, 4], [False]):
        with pytest.raises(ValueError):
            adc_rixs.analyze(a, b, core_indices=selection)
    with pytest.raises(ValueError, match='CVS'):
        adc_rixs.analyze(a, a)
    with pytest.raises(ValueError, match='spectators'):
        adc_rixs.analyze(valence(a._scf, tuple(range(6))), b)
    es = copy(b._adc_es)
    es.E = np.asarray(a._adc_es.E).copy()
    with pytest.raises(ValueError, match='exceed'):
        adc_rixs.analyze(a, replace(b, _adc_es=es))
    with pytest.raises(ValueError, match='residuals'):
        adc_rixs.analyze(a, replace(b, residual=np.ones(3)))
    with pytest.raises(ValueError):
        adc_rixs.analyze(a, b, degeneracy_tol=-1.)


@pytest.mark.parametrize('options', [
    {'incident_ev': []}, {'incident_ev': [-1.]}, {'incident_ev': [np.inf]},
    {'loss_ev': None}, {'emission_ev': [3.]}, {'emission_ev': [-1.], 'loss_ev': None},
    {'gamma_ev': np.nan}, {'gamma_ev': 0.}, {'gamma_ev': [-1.]}, {'gamma_ev': [1., 1.]},
    {'elastic': 1}, {'orientational_average': 1}, {'fwhm_ev': .2j}, {'fwhm_ev': True},
    {'elastic': True, 'fwhm_ev': [.1]}, {'block_size': 0}, {'block_size': 1.2},
    {'polarization': [[1., 0., 0.], [1., 1., 0.]]}, {'device': 'cuda'}])
def test_map_options(options):
    e = np.array([1., 0., 0.])
    r = model([500.], [11.], [e], [[2*e]])
    opts = dict(incident_ev=[50.], loss_ev=[1.], gamma_ev=.3, fwhm_ev=.1)
    with pytest.raises(ValueError):
        adc_rixs.spectrum(r, **dict(opts, **options))


def test_zero_fluctuation_potential_exact_residues():
    # Analytic non-interacting spectator limit in canonical HF orbitals.
    # The valence singlet 4 -> 5 can emit only through the pole 0 -> 5.
    mf = rhf('O 0 0 0; H 0 .757 .586; H 0 -.757 .586')
    mf._eri = np.zeros_like(mf._eri)
    a = solver(mf, 1, frozen=(0,))
    b = adc_ops.core_states(a, (0,), 2)
    result = adc_rixs.analyze(a, b)
    r = mf.mo_coeff[:, 0] @ mf.mol.intor('int1e_r') @ mf.mo_coeff
    poles = mf.mo_energy[[5, 6]]-mf.mo_energy[0]
    assert_allclose(result['core_energy'], poles, atol=1.e-13)
    assert_allclose(result['emission'][0, 1], 0., atol=1.e-14)
    assert_allclose(result['absorption'], np.sqrt(2)*b.U[:2, :2].T @ r[:, 5:].T, atol=1.e-13)
    x = np.array([530., 545.])
    f = adc_rixs.amplitudes(result, x, gamma_ev=.34, elastic=True)['tensor']
    u = a._adc_es.U[6, 0]
    for row, w in zip(f, x, strict=True):
        p = 1./(poles-(w+.17j)/HARTREE2EV)
        elastic = 2.*sum(p[j]*np.outer(r[:, j+5], r[:, j+5]) for j in range(2))
        inelastic = -u*np.sqrt(2.)*p[0]*np.outer(r[:, 4], r[:, 5])
        assert_allclose(row[0], elastic, rtol=4.e-12, atol=1.e-13)
        assert_allclose(row[1], inelastic, rtol=4.e-12, atol=1.e-13)


def test_invalid_signed_moments():
    e = np.array([1., 0., 0.])
    r = model([50., 55.], [11.], [e, e], [[2*e, e]])
    for change in [dict(core_groups=((1, 0),)), dict(core_groups=((0, 1),)),
                   dict(core_indices=[0, 0]), dict(absorption=np.zeros((1, 3))),
                   dict(emission=np.full((1, 2, 3), np.nan)),
                   dict(core_energy=[.1, .5]), dict(valence_energy=[-1.])]:
        with pytest.raises(ValueError):
            adc_rixs.amplitudes(dict(r, **change), [50.], gamma_ev=.5)


def test_unresolved_detector_and_angular_invariants():
    rng = np.random.default_rng(112)
    sample = model([47., 49.], [5.], rng.normal(size=(2, 3)), rng.normal(size=(1, 2, 3)))
    x = np.linspace(46., 50., 8)
    opts = dict(gamma_ev=.31, fwhm_ev=.23)
    free = adc_rixs.spectrum(sample, x, [5.], **opts)
    tensor = adc_rixs.amplitudes(sample, x, gamma_ev=.31)['tensor'][:, 0]
    norm = np.sum(abs(tensor)**2, axis=(1, 2))
    phase = (ALPHA/HARTREE2EV)**4*x*(x-5.)**3*2/(np.pi*.23)
    swap = np.einsum('kij,kji->k', tensor, tensor.conj()).real
    trace = abs(tensor.trace(axis1=1, axis2=2))**2
    magic = np.rad2deg(np.arccos(1./np.sqrt(3.)))
    for theta in (0., 36., magic, 90., 180.):
        out = adc_rixs.spectrum(sample, x, [5.], angle_deg=theta, **opts)
        assert out['units'] == 'a0^2/sr/eV' and out['orientational_average']
        a = np.deg2rad(theta)
        s = np.sin(a)**2
        # Twice the angular average over two analyzers in Vitols et al.,
        # Eq. 2, using the present electric-dipole KHD tensor and units.
        avg = ((2.-.5*s)*norm+(.75*s-.5)*(swap+trace))/15.
        assert_allclose(out['total'][:, 0], 2.*phase*avg, rtol=2.e-13)
        # Sum the two orthogonal outgoing polarizations explicitly in the lab.
        channels = [adc_rixs.spectrum(sample, x, [5.], polarization=([0., 0., 1.], z),
                                      orientational_average=True, **opts)
                    for z in ([0., 1., 0.], [np.cos(a), 0., -np.sin(a)])]
        for key in ('total', 'direct', 'interference'):
            assert_allclose(out[key], sum(q[key] for q in channels), rtol=3.e-12,
                            atol=3.e-14*free['total'].max())
            if theta == magic:
                assert_allclose(4*np.pi*out[key], free[key], atol=2.e-13*free['total'].max())
    for bad in [True, np.nan, [90.], -1., 181.]:
        with pytest.raises(ValueError, match='angle'):
            adc_rixs.spectrum(sample, x, [5.], angle_deg=bad, **opts)
    with pytest.raises(ValueError, match='angle'):
        adc_rixs.spectrum(sample, x, [5.], angle_deg=0., polarization=np.eye(3)[:2], **opts)


def test_isolated_resonance_times_branching_fraction(sample):
    # At resonance a single integrated line reduces to the XAS peak
    # cross section times the branching ratio A_cf / Gamma_c.
    a, b = sample
    full = adc_rixs.analyze(a, b)
    ci = int(np.argmax(np.linalg.norm(full['absorption'], axis=1)))
    vi = int(np.argmax(np.linalg.norm(full['emission'][:, ci], axis=1)))
    only = dict(core_indices=[ci], valence_indices=[vi])
    r = adc_rixs.analyze(a, b, **only)
    xes = adc_ops.core_valence(a, b, direction='emission', initial=ci, **only)
    gamma, width = .4, .3
    x = r['core_energy']*HARTREE2EV
    y = r['valence_energy']*HARTREE2EV
    peak = adc_rixs.spectrum(r, x, y, gamma_ev=gamma, fwhm_ev=width)['total'][0, 0]
    pole_width = gamma/HARTREE2EV
    strength = np.sum(r['absorption']**2)
    xas = (4*np.pi**2/3)*ALPHA*r['core_energy'][0]*strength*2/(np.pi*pole_width)
    fraction = xes['rate_length_au'][0]/pole_width
    assert 0. < fraction < 1.
    assert_allclose(peak*(np.pi*width/2), xas*fraction, atol=0., rtol=2.e-12)


def test_nonprefix_unrestricted_spin_selection():
    from benchmarks.adc_rixs import checks, determinant_reference
    from benchmarks.uadc import native
    mf = reference(1)
    frozen = (2, 3, 4, 5, 6)
    a, _ = native(mf, 'ee', ((1,)+frozen, (0,)+frozen))
    b = adc_ops.core_states(a, ((1,), (0,)), 3)
    result = adc_rixs.analyze(a, b)
    delta = checks(result, determinant_reference(mf, result, frozen))
    assert max(delta.values()) < 1.e-6, delta
