"""Line amplitudes, thermal weights and closure of vibrational RIXS."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import factorial

from benchmarks import adc_rixs_vibronic as checks
from electrolites import _vibronic_fc as fc, adc_rixs, adc_rixs_vibronic as rv

X = np.array([499.9, 500., 500.1, 500.3])
Y = np.array([-.25, 0., .25, 4.96, 5., 5.4, 500., 502.])
POL = np.array([[1., -1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)


def sample():
    a = np.array([1., .2j, .5])
    return checks.model([500.], [5.], [a], [[.4*a]])


def pair():
    rng = np.random.default_rng(889)

    def array(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    return checks.model([500., 500., 500.3], [5., 5.], array(3, 3), array(2, 3, 3),
                        cg=((0, 1), (2,)), vg=((0, 1),))


def modes():
    return rv.Harmonic([1000.], np.array([[.4]]), np.array([[-.6]]))


def test_generating_function_against_hermite_quadrature():
    # Different frequency sets, noncommuting rotations and a reflection.
    f = checks.rotated(1, 1)
    f.core_rotation[0, :, 0] *= -1
    levels = fc.basis(2, 7)
    assert len(levels) == 36 and np.all(levels.quanta.sum(axis=1) <= 7)
    states = []
    functions = []
    x, w = checks._grid(2, 46)
    for key in ('core', 'valence'):
        omega, k, rot = checks._surface(f.frequency, f, key, 0)
        states.append(fc.Surface(omega, rot, k/np.sqrt(f.frequency)))
        functions.append(checks._wave(x, f.frequency, omega, k, rot, levels.quanta))
    expect = (functions[0]*w) @ functions[1].T
    direct = fc.overlaps(*states, levels, levels)
    reverse = fc.overlaps(*states[::-1], levels, levels)
    assert_allclose(direct, expect, atol=1.e-12, rtol=0.)
    assert_allclose(reverse, direct.T, atol=1.e-13, rtol=0.)


def test_molecular_control():
    result = checks.molecule(0, fit=True)
    assert result['ground'] < 1.e-7 and result['valence'] < 1.e-7
    assert 0. < result['coverage'] < 1. and 0. < result['retained'] < 1.


def test_two_mode_holstein():
    row = checks.holstein(.25)
    assert_allclose(row['combination'], .13033332386, atol=1.e-10)
    assert row['tensor'] < 1.e-10


@pytest.mark.parametrize('include', [False, True])
@pytest.mark.parametrize('selector', [{}, dict(polarization=POL), dict(angle_deg=68.),
                                      dict(polarization=POL, orientational_average=True)])
def test_electronic_limit_every_analyzer(include, selector):
    s = pair()
    h = rv.Harmonic([1000.], np.zeros((3, 1)), np.zeros((2, 1)))
    settings = dict(gamma_ev=[.2, .2, .4])
    opts = dict(include_ground=include, max_core=2, max_final=2, **settings)
    a = rv.amplitudes(s, h, X, **opts)
    b = adc_rixs.amplitudes(s, X, elastic=include, **settings)
    assert_allclose(a['tensor'][:, 0, :, 0], b['tensor'], atol=1.e-10, rtol=0.)
    assert_allclose(a['tensor'][:, 0, :, 1:], 0., atol=1.e-13)
    assert_allclose(a['core_origin_ev'], b['core_ev'])
    assert_allclose(a['final_origin_ev'], b['final_ev'])
    assert_allclose(a['final'], b['final'])
    assert_allclose(a['core_coverage'], 1.)
    assert_allclose(a['final_coverage'], 1.)
    ref = adc_rixs.spectrum(s, X, Y, elastic=include, fwhm_ev=.1, **settings, **selector)
    for temp in (0., 1200.):
        r = rv.spectrum(s, h, X, Y, fwhm_ev=.1, temperature=temp, max_initial=2, **opts, **selector)
        pop = 1.-np.exp(-3.*1000*checks.EV/(checks.KB*temp)) if temp else 1.
        assert_allclose(r['retained_population'], pop, atol=1.e-14)
        assert r['units'] == ref['units']
        for key in ('total', 'direct', 'interference'):
            assert_allclose(r[key], ref[key]*pop, atol=2.e-10, rtol=2.e-11)


def test_elastic_raman_and_thermal_reciprocity():
    omega = 1000.*checks.EV
    temp = 725.
    x = np.array([500., 500.-omega])
    s = sample()
    s['absorption'] = s['absorption'].real
    a = rv.amplitudes(s, modes(), x, gamma_ev=.3, max_core=15, max_final=1, max_initial=1,
                      temperature=temp, include_ground=True)
    assert_allclose(a['line_ev'][:, 0], [[0., omega], [-omega, 0.]], atol=1.e-14)
    stokes = a['tensor'][0, 0, 0, 1]
    anti = a['tensor'][1, 1, 0, 0]
    assert np.linalg.norm(stokes) > 1.
    assert_allclose(stokes, anti.T, atol=1.e-10, rtol=0.)
    p = a['initial_weight']
    assert_allclose(p[1]/p[0], np.exp(-omega/(temp*checks.KB)), atol=1.e-14)


def test_line_strengths_and_energy_conservation():
    s = sample()
    opts = dict(gamma_ev=.25, max_core=7, max_initial=1, temperature=650.,
                include_ground=True, max_final=4)
    a = rv.amplitudes(s, modes(), X, **opts)
    spec = rv.spectrum(s, modes(), X, Y, fwhm_ev=[.11, .25], polarization=POL, **opts)
    # The independent sum contracts each analyzer on the complex tensor
    # first, then sums over final lines and the thermal mixture.
    expectation = np.zeros_like(spec['total'])
    for i, f, j in np.ndindex(a['line_ev'].shape):
        p = a['initial_weight'][i]
        width = (.11, .25)[f]/2
        loss = a['line_ev'][i, f, j]
        line = width/np.pi/((Y-loss)**2+width**2)
        amp = POL[1].conj() @ a['tensor'][:, i, f, j] @ POL[0]
        expectation += p*np.outer(abs(amp)**2, line)
    from pyscf.data.nist import ALPHA
    expectation *= (ALPHA/checks.H)**4*X[:, None]*np.maximum(X[:, None]-Y, 0.)**3
    assert_allclose(spec['total'], expectation, atol=1.e-14, rtol=1.e-12)
    assert spec['total'][:, -1].max() == 0.
    assert spec['interference'].min() < 0.
    for i, x in enumerate(X):
        emitted = rv.spectrum(s, modes(), [x], emission_ev=x-Y[:-2], polarization=POL,
                              fwhm_ev=[.11, .25], block_size=2, **opts)
        for key in ('total', 'direct', 'interference'):
            assert_allclose(emitted[key][0], spec[key][i, :-2], atol=1.e-12, rtol=2.e-11)


def test_elastic_closure_and_displaced_final_poisson_limit():
    h = modes()
    gamma = 2.e10
    a = rv.amplitudes(sample(), h, [500.], max_core=32, max_final=12, gamma_ev=gamma,
                      include_ground=True)
    v = a['tensor'][0, 0, :, :, 0, 0]*(-.5j*gamma)/checks.H
    assert_allclose(v[0, 0], 1., atol=1.e-10)
    assert_allclose(v[0, 1:], 0., atol=1.e-10)
    n = np.arange(13)
    k = h.valence_displacement[0, 0]
    target = np.exp(-k*k/4)*(-k/np.sqrt(2.))**n/np.sqrt(factorial(n))
    assert_allclose(v[1], .4*target, atol=1.e-10, rtol=0.)
    # Different intermediate quanta interfere destructively in this limit.
    assert_allclose(np.linalg.norm(v[1]), .4, atol=1.e-12, rtol=0.)


def test_zero_zero_and_parity():
    h = rv.Harmonic([1000.], [[0.]], [[0.]], core_frequency=[[1600.]], valence_frequency=[[810.]])
    a = rv.amplitudes(sample(), h, X, max_core=12, max_final=5, gamma_ev=.3, include_ground=True)
    assert_allclose(a['core_origin_ev'], [500.+300.*checks.EV])
    assert_allclose(a['final_origin_ev'], [0., 5.-95.*checks.EV])
    assert_allclose(a['tensor'][:, :, :, 1::2], 0., atol=1.e-14)
    assert np.linalg.norm(a['tensor'][:, :, :, 2]) > 1.
    moved = replace(h, core_displacement=[[.8]])
    b = rv.amplitudes(sample(), moved, X, max_core=12, max_final=5, gamma_ev=.3)
    assert_allclose(b['core_origin_ev'], [500.+(300.-.5*1600.**2/1000.*.8**2)*checks.EV])
    assert np.linalg.norm(b['tensor'][:, :, :, 1]) > 1.


def test_electronic_gauge():
    s = pair()
    h = rv.Harmonic([860.], [[1.], [1.], [-.2]], [[.5], [.5]])
    rng = np.random.default_rng(19)

    def unitary():
        return np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]

    c = np.eye(3, dtype=complex)
    c[:2, :2], c[2, 2] = unitary(), 1j
    f = unitary()
    rotated = dict(s, absorption=c @ s['absorption'],
                   emission=np.einsum('ij,jka,lk->ila', f, s['emission'], c.conj()))
    opts = dict(gamma_ev=.38, max_core=9, max_final=4, include_ground=True)
    p, q = (rv.amplitudes(state, h, X, **opts)['tensor'] for state in (s, rotated))
    assert_allclose(q[:, :, 0], p[:, :, 0], atol=1.e-11)
    assert_allclose(q[:, :, 1:], np.einsum('ij,axjbyz->axibyz', f, p[:, :, 1:]), atol=1.e-11)
    m, n = (rv.spectrum(state, h, X, Y, fwhm_ev=.2, **opts) for state in (s, rotated))
    for key in ('total', 'direct', 'interference'):
        assert_allclose(m[key], n[key], atol=2.e-10, rtol=2.e-11)


def test_degenerate_vibrational_shell_rotation():
    # A complete shell of the isotropic core oscillator is arbitrary.
    h = rv.Harmonic([900., 900.], [[.4, .6]], [[.7, .5]])
    rt = replace(h, core_rotation=[[[.6, -.8], [.8, .6]]])
    opts = dict(gamma_ev=.18, max_core=6, max_final=3, include_ground=True)
    a, b = (rv.spectrum(sample(), m, X, Y, fwhm_ev=.13, **opts) for m in (h, rt))
    for key in ('total', 'direct', 'interference'):
        assert_allclose(a[key], b[key], atol=1.e-10, rtol=1.e-12)


def test_normal_coordinate_sign_reversal():
    m = modes()
    reverse = replace(m, core_displacement=-m.core_displacement,
                      valence_displacement=-m.valence_displacement)
    opts = dict(max_core=8, max_initial=3, max_final=4, temperature=490.,
                gamma_ev=.2, include_ground=True)
    a, b = (rv.amplitudes(sample(), h, X, **opts) for h in (m, reverse))
    for i, f, n in np.ndindex(a['line_ev'].shape):
        assert_allclose(a['tensor'][:, i, f, n], (-1)**(i+n)*b['tensor'][:, i, f, n],
                        atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('kw', [
    dict(frequency=[-2.]), dict(frequency=[0.]), dict(frequency=[1.j]), dict(frequency=[np.nan]),
    dict(core_displacement=[.5]), dict(valence_displacement=[[np.inf]]),
    dict(core_frequency=[[True]]), dict(valence_frequency=[[-1.]]), dict(core_rotation=[[[.99]]]),
    dict(valence_rotation=[[[1., 0.]]])])
def test_reject_invalid_well(kw):
    with pytest.raises(ValueError):
        rv.amplitudes(sample(), replace(modes(), **kw), X, gamma_ev=.3, max_final=2, max_core=3)


@pytest.mark.parametrize('kw', [
    dict(max_core=1.e2), dict(max_initial=True), dict(max_final=-1), dict(max_core=10**10),
    dict(max_elements=20), dict(max_elements=1.2), dict(temperature=np.nan),
    dict(temperature=-1.), dict(gamma_ev=0.), dict(block_size=0), dict(include_ground='yes')])
def test_invalid_options(kw):
    opts = dict(gamma_ev=.3, max_core=3, max_final=2)
    with pytest.raises(ValueError):
        rv.amplitudes(sample(), modes(), X, **(opts | kw))


def test_reject_nonphysical_origins():
    for d in ((100., 0.), (0., 13.)):
        h = replace(modes(), core_displacement=[[d[0]]], valence_displacement=[[d[1]]])
        with pytest.raises(ValueError, match='0-0'):
            rv.amplitudes(sample(), h, X, gamma_ev=.3, max_final=2, max_core=3)


def test_degenerate_groups_must_share_well_and_width():
    h = rv.Harmonic([860.], [[1.], [1.], [-.2]], [[.5], [.5]])
    opts = dict(gamma_ev=.2, fwhm_ev=.1, max_core=5, max_final=1)
    for choice in (replace(h, core_displacement=[[.5], [1.], [-.2]]),
                   replace(h, valence_frequency=[[100.], [120.]]),
                   replace(h, core_rotation=[[[1.]], [[-1.]], [[1.]]])):
        with pytest.raises(ValueError, match='degenerate'):
            rv.spectrum(pair(), choice, X, Y, **opts)
    for key, value in [('fwhm_ev', [.1, .2]), ('gamma_ev', [.2, .3, .2])]:
        with pytest.raises(ValueError, match='degenerate'):
            rv.spectrum(pair(), h, X, Y, **(opts | {key: value}))


@pytest.mark.parametrize('temp', [0., 1., 350., 900.])
def test_default_thermal_tail(temp):
    h = rv.Harmonic([560., 940.], [[.3, .1]], [[-.2, .7]])
    a = rv.amplitudes(sample(), h, [500.], gamma_ev=.3, max_core=3, max_final=2, temperature=temp)
    assert 1.-1.e-8 <= a['retained_population'] <= 1.+1.e-14
    if temp > 1.:
        assert len(a['initial_quanta']) > 1


def test_budget_counts_map_and_emission_workspace():
    with pytest.raises(ValueError, match='max_elements'):
        rv.spectrum(sample(), modes(), X, fwhm_ev=.1, gamma_ev=.3, emission_ev=np.ones(400),
                    max_core=1, max_final=4, max_elements=2200)
    with pytest.raises(ValueError, match='max_elements'):
        rv.spectrum(sample(), modes(), X, np.ones(400), fwhm_ev=.1, gamma_ev=.3,
                    max_core=1, max_final=0, max_elements=1200)


def test_vertical_gradient_mode_and_dimension_checks():
    from pyscf.data import nist
    from benchmarks.adc_vibration import diatomic
    mol = diatomic('Li', 1.527)
    stretch = np.array([0., 0., -1., 0., 0., 1.])
    hessian = .12*np.outer(stretch, stretch)
    gradients = .03*stretch.reshape(1, 2, 3)
    mass = np.array([7., 2.])
    result = rv.vertical_gradient(mol, hessian, gradients, -gradients, mass=mass)
    reduced = mass.prod()/mass.sum()*nist.AMU2AU
    omega = np.sqrt(.12/reduced)
    assert_allclose(result.frequency, [omega*nist.HARTREE2WAVENUMBER], atol=.005, rtol=0.)
    assert_allclose(abs(result.core_displacement), .03/np.sqrt(reduced*omega**3), atol=1.e-7)
    assert_allclose(result.core_displacement, -result.valence_displacement)
    with pytest.raises(ValueError, match='unstable'):
        rv.vertical_gradient(mol, -hessian, gradients, gradients)
    with pytest.raises(ValueError, match='no modes'):
        rv.vertical_gradient(mol, hessian, gradients, gradients, cutoff=9000.)
    with pytest.raises(ValueError, match='gradients'):
        rv.vertical_gradient(mol, hessian, gradients[0], gradients)


@pytest.mark.parametrize('distorted', [False, True])
def test_first_and_second_raman_amplitudes_against_time_propagation(distorted):
    from electrolites import rraman
    vec = np.array([.6, -.3, .25])
    s = checks.model([500.], [5.], [vec], [[vec]])
    h = checks.rotated(1, 1)
    if not distorted:
        h = replace(h, core_rotation=None, core_frequency=None)
    gamma = .17
    a = rv.amplitudes(s, h, X, max_core=36, max_final=2, gamma_ev=gamma, include_ground=True)
    r = rraman.spectrum(h.frequency, h.core_displacement[0], a['core_origin_ev'][0]/checks.EV,
                        vec, laser=X/checks.EV, gamma=.5*gamma/checks.EV, sigma=0., order=2,
                        excited_frequency=h.core_frequency[0] if distorted else None,
                        duschinsky=h.core_rotation[0] if distorted else None)
    assert_allclose(a['line_ev'][0, 0, 1:], r['frequency']*checks.EV, atol=1.e-13)
    assert_allclose(a['tensor'][:, 0, 0, 1:], r['polarizability'], atol=1.e-9, rtol=0.)
