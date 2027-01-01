"""CW magnetic absorption. Closed forms, independent dynamics and native controls."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import trapezoid
from scipy.linalg import block_diag, expm
from scipy.spatial.transform import Rotation

from benchmarks.aniso_cw_epr import axial_limit, hemin, native, powder
from electrolites import aniso, aniso_cw_epr as cw, aniso_zeem

X, Y, Z = np.eye(3)


def half(g=2.):
    s = aniso._spin(.5)
    return aniso.SpinOrbitModel([0., 0.], s, (g-aniso.GE)*s)


def peak(x, gamma):
    return gamma/np.pi/(x*x+gamma**2)


def test_isotropic_signed_field_and_closed_derivative():
    g, gamma, temp = 2.167, .048, 2.
    b = np.array([-.31, .31, .31, 0., .55])
    nu = np.array([0., 9.4, 9.45, 11., 15.])
    r = cw.spectrum(half(g), b, nu, temp, hwhm_ghz=gamma, orientation=[1., -2., 3.])
    gap = b[:, None]*g*cw.MUB_GHZ
    pop = np.tanh(gap/(2*cw.KB_GHZ*temp))
    strength = g**2/4

    def dp(x):
        return -2*x*gamma/np.pi/(x*x+gamma**2)**2

    d = peak(nu-gap, gamma)-peak(nu+gap, gamma)
    signal = strength*d*pop
    slope = strength*g*cw.MUB_GHZ*((1.-pop**2)*d/(2*cw.KB_GHZ*temp)
                                  - pop*(dp(nu-gap)+dp(nu+gap)))
    assert_allclose(r.absorption, signal, atol=1.e-12)
    assert_allclose(r.field_derivative, slope, atol=2.e-10)
    assert_array_equal(r.absorption[:, 0], 0.)
    assert_array_equal(r.field_derivative[:, 0], 0.)
    assert (r.absorption >= 0.).all()
    para = cw.spectrum(half(g), b, nu, temp, hwhm_ghz=gamma, orientation=Z, polarization='parallel')
    assert_array_equal(para.absorption, 0.)
    avg = cw.spectrum(half(g), b, nu, temp, hwhm_ghz=gamma, order=7)
    assert_allclose(avg.absorption, signal, atol=1.e-12)
    assert_allclose(avg.field_derivative, slope, atol=2.e-10)


def test_frequency_area_and_field_sweep_jacobian():
    # Fixed frequency-domain linewidth. The field Jacobian appears once,
    # on integration over the field axis, even with no explicit division.
    gamma, nu = .015, 9.5
    for g in (1.8, 2.25):
        rate = cw.MUB_GHZ*g
        b0 = nu/rate
        freq = np.linspace(0., 95., 47501)
        b = np.linspace(.5*b0, 1.5*b0, 4001)
        kwargs = dict(orientation=Z, hwhm_ghz=gamma, derivative=False)
        fixed = cw.spectrum(half(g), b0, freq, .004, **kwargs)
        scan = cw.spectrum(half(g), b, nu, .004, **kwargs)
        assert fixed.field_derivative is None
        assert_allclose(trapezoid(fixed.absorption, x=freq),
                        .25*g*g*2/np.pi*np.arctan(nu/gamma), rtol=2.e-5)
        scaled = rate*trapezoid(scan.absorption, x=b)
        assert_allclose(scaled, .25*g*g, rtol=.003)
        assert_allclose(b[scan.absorption.argmax()], b0)


def test_degenerate_projectors_and_high_temperature_population():
    rng = np.random.default_rng(196)
    a = rng.normal(size=(3, 4, 4))+1j*rng.normal(size=(3, 4, 4))
    a += a.conj().swapaxes(-1, -2)
    u = block_diag(*[expm(.4j*x[:2, :2]) for x in a[:2]])
    values = []
    for op in (a, u.conj().T @ a @ u):
        m = aniso.SpinOrbitModel([0., 0., 1., 1.], 0.*op, op)
        lines = cw.lines(m, 0., 5., orientation=Z)
        z = aniso_zeem.spectrum(m, [0.], Z).transitions(0)
        assert_array_equal(lines.sizes, [[2, 2]])
        assert_allclose(lines.strength_mu_b2, z.unpolarized_mu_b2)
        assert_allclose(lines.strength_mu_b2, .5*np.linalg.norm(a[:2, :2, 2:])**2)
        assert_allclose(lines.population_difference, .5*np.tanh(1/(10*aniso.KB_CM)))
        r = cw.spectrum(m, 0., [28., 29., 31.], 5., hwhm_ghz=.9, orientation=Z)
        values.append((r.absorption, r.field_derivative))
    assert_allclose(values[0], values[1], atol=1.e-12)
    sticks = cw.lines(half(), .35, 1.e17, orientation=Z)
    assert_allclose(sticks.population_difference, .35*cw.MUB_GHZ/(1.e17*cw.KB_GHZ), atol=0.)
    assert cw.lines(half(), 0., 5., orientation=Z).weight_mu_b2.size == 0


def test_matrix_exponential_and_full_liouville_solve():
    rng = np.random.default_rng(621)
    a = rng.normal(size=(3, 5, 5))+1j*rng.normal(size=(3, 5, 5))
    a += a.conj().swapaxes(-1, -2)
    m = aniso.SpinOrbitModel([0., 0., 1.2, 2.3, 5.8], 0.*a, a)
    n, e = np.array([1., 2., -2.])/3, np.array([-1., 2., 2.])/3
    temperature, nu, gamma = 2.4, 39.6, 3.2
    probe = np.einsum('a,aij->ij', e, a)
    static = cw.MUB_GHZ*np.einsum('a,aij->ij', n, a)

    def independent(field):
        h = cw.GHZ_PER_CM*np.diag(m.energies_cm)+field*static
        rho = expm(-h/(cw.KB_GHZ*temperature))
        rho /= np.trace(rho)
        identity = np.eye(5)
        liouvillian = np.kron(h, identity)-np.kron(identity, h.T)
        source = (probe @ rho-rho @ probe).ravel()
        y = np.linalg.solve((nu+1j*gamma)*np.eye(25)-liouvillian, source)
        return -np.vdot(probe.ravel(), y).imag/np.pi

    b, step = np.array([0., -.02, .13, .36]), 1.e-5
    scan = cw.spectrum(m, b, nu, temperature, orientation=n, polarization=e, hwhm_ghz=gamma)
    values = np.stack([[independent(field+i*step) for field in b] for i in (-2, -1, 0, 1, 2)])
    d = np.array([1., -8., 0., 8., -1.]) @ values/(12*step)
    assert_allclose(scan.absorption, values[2], atol=1.e-13)
    assert_allclose(scan.field_derivative, d, atol=3.e-10)


def test_avoided_crossing_turning_point_and_two_resonances():
    # The gap has zero slope at B=0. A field-domain stick conversion
    # would be singular at the minimum.
    a = np.zeros((3, 2, 2), complex)
    a[2], a[0] = 2*aniso._spin(.5)[:2]
    m = aniso.SpinOrbitModel([0., 9./cw.GHZ_PER_CM], 0.*a, a)
    root = np.sqrt(10.**2-9.**2)/(2*cw.MUB_GHZ)
    scan = cw.spectrum(m, [-root, 0., root], [9., 10.], 1., orientation=Z,
                       polarization=X, hwhm_ghz=.001)
    assert np.isfinite(scan.absorption).all()
    assert scan.absorption[1, 0] > 1.e5*scan.absorption[0, 0]
    assert scan.absorption[0, 1] > 1.e5*scan.absorption[1, 1]
    assert_allclose(scan.absorption[0], scan.absorption[-1])
    assert_allclose(scan.field_derivative[1], 0., atol=1.e-12)


def test_finite_modulation_and_derivative_limit():
    b, nu = np.array([.32, .34]), [9.46, 9.54]
    opts = dict(hwhm_ghz=.25, orientation=Z)
    model = half()
    expected = cw.spectrum(model, b, nu, 4., **opts).field_derivative
    for amplitude in (0., 1.e-7):
        value = cw.first_harmonic(model, b, nu, 4., modulation_t=amplitude, **opts)
        assert_allclose(value, expected, rtol=1.e-7)
    t = np.arange(512)*2*np.pi/512
    amp = .02
    y = cw.spectrum(model, b+amp*np.cos(t[:, None]), nu, 4., derivative=False, **opts)
    ref = 2/amp*np.einsum('k,kij->ij', np.cos(t), y.absorption)/len(t)
    value = cw.first_harmonic(model, b, nu, 4., modulation_t=amp, points=64, **opts)
    assert_allclose(value, ref, atol=1.e-11)
    assert np.max(abs(value-expected)) > .1


def test_hemin_selection_rules_and_angular_average():
    m = hemin()
    reference = np.array([5.75106028, 1.86610542])
    for alpha in (0., 30., 45., 60., 90.):
        lines = cw.lines(m, 7.5, 2., orientation=X, polarization=alpha)
        assert_allclose(lines.frequency_ghz[:2], [460.4262975, 870.8010165], atol=2.e-7)
        frac = np.sin(np.deg2rad(alpha))**2
        assert_allclose(lines.weight_mu_b2[:2], reference*[frac, 1.-frac], atol=1.e-8)
    g = cw.lines(m, 0., 36., orientation=Z)
    assert_allclose(g.frequency_ghz/cw.GHZ_PER_CM, [2*6.93, 6*6.93, 4*6.93])
    assert_array_equal(g.sizes, 2)
    # Digital powder with the exact integral over the microwave azimuth.
    y = powder(order=53, hwhm_ghz=24.)
    assert_allclose(y, axial_limit(160, 24.), atol=4.5e-6)
    assert y[0, 1] > y[1, 1] and y[0, 0] < y[1, 0]


def test_crystal_microwave_direction_and_azimuth_integral():
    m = hemin()
    r = Rotation.random(random_state=180).as_matrix()
    n, x, y = r
    c = np.cos(np.deg2rad(27.))
    p = [c*n+np.sqrt(1.-c*c)*(np.cos(a)*x+np.sin(a)*y) for a in np.arange(8)*np.pi/4]
    opts = dict(orientation=n, hwhm_ghz=3.)
    scans = [cw.spectrum(m, 1., [140., 240.], 1., polarization=v, **opts) for v in p]
    avg = cw.spectrum(m, 1., [140., 240.], 1., polarization=27., **opts)
    assert_allclose(np.mean([s.absorption for s in scans], axis=0), avg.absorption)
    assert_allclose(np.mean([s.field_derivative for s in scans], axis=0), avg.field_derivative)


def test_all_pairs_in_native_zeeman_tables():
    results = list(native())
    assert sum(count for _, count, _, _ in results) == 49155
    for _, _, gap, pop in results:
        assert gap < .00190 and pop < 3.8e-7


@pytest.mark.parametrize('opts', [dict(temperature=0.), dict(fields=[np.nan]), dict(frequencies=-1.),
                                  dict(hwhm_ghz=0.), dict(polarization=True), dict(order=13),
                                  dict(polarization=X), dict(polarization='unknown')])
def test_invalid_parameters(opts):
    kwargs = dict(temperature=3., fields=.35, frequencies=9.5, hwhm_ghz=.1)
    kwargs.update(opts)
    with pytest.raises(ValueError):
        cw.spectrum(half(), **kwargs)


def test_invalid_ensembles_and_modulation():
    a = aniso.Center(hemin(), 2)
    with pytest.raises(ValueError, match='canonical'):
        cw.lines(aniso.couple([a, a]), 1., 3., orientation=Z)
    for opts in (dict(modulation_t=-.1), dict(modulation_t=.1, points=1)):
        with pytest.raises(ValueError):
            cw.first_harmonic(half(), .33, 9.4, 4., hwhm_ghz=.1, **opts)
