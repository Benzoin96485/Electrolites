"""Independent oscillator quadrature and line sums for electron spectra."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist
from scipy.special import erf, eval_genlaguerre, eval_hermite, factorial, gammaln, roots_hermite, voigt_profile

from electrolites.adc_ion_vibration import Band

EV = nist.HARTREE2EV/nist.HARTREE2WAVENUMBER
KT = nist.BOLTZMANN/nist.HARTREE2J*nist.HARTREE2WAVENUMBER


def _quadrature(band, initial, final):
    """Direct integration of normalized Hermite wavefunctions in two modes."""
    j = np.eye(2) if band.duschinsky is None else band.duschinsky
    x = np.diag(np.sqrt(band.frequency)) @ j @ np.diag(band.final_frequency**(-.5))
    k = band.displacement
    h = np.eye(2)+x.T @ x
    y0 = -np.linalg.solve(h, x.T @ k)
    u0 = x @ y0 + k
    prefactor = np.sqrt(abs(np.linalg.det(x))/np.linalg.det(h))*2/np.pi
    prefactor *= np.exp(-.5*(y0 @ y0 + u0 @ u0))
    t, w = np.polynomial.hermite.hermgauss(12)
    z = np.stack(np.meshgrid(t, t)).reshape(2, -1)
    y = y0[:, None] + np.linalg.solve(np.linalg.cholesky(h).T, np.sqrt(2.)*z)
    u = x @ y + k[:, None]

    def polynomial(r, n):
        a = n[:, :, None]
        return (eval_hermite(a, r)/np.sqrt(2.**a*factorial(a))).prod(axis=1)

    weight = prefactor*np.outer(w, w).ravel()*polynomial(y, final)*polynomial(u, initial)
    return weight.sum(axis=1), weight @ u.T


@pytest.mark.parametrize('j', [None, [[0., -1.], [1., 0.]], [[.8, .6], [-.57, .76]]])
def test_signed_integrals_against_hermite_quadrature(j):
    op = np.array([[.8, -.2], [.18, .41], [-.33, -.13]])
    band = Band('ip', [412., 663.], [.6, -.72], 8.2, op[0] @ op[0],
                final_frequency=None if j is None else [720., 402.], duschinsky=j,
                dyson_gram=op @ op.T)
    data = band.lines(6, temperature=435., max_initial=4)
    i, f = data['initial_quanta'], data['final_quanta']
    t, x = _quadrature(band, i, f)
    assert_allclose(data['fc_amplitude'], t, atol=4.e-15, rtol=0.)
    assert_allclose(data['coordinate_amplitude'], x, atol=6.e-15, rtol=0.)
    p = np.exp(-(i @ band.frequency)/(KT*435.))*np.prod(-np.expm1(-band.frequency/(KT*435.)))
    weight = p*np.sum((t[:, None]*op[0]+x @ op[1:])**2, axis=1)
    assert_allclose(data['weight'], weight, atol=1.e-14, rtol=2.e-13)
    assert_allclose(data['population'], p, atol=1.e-14)
    assert_allclose(data['energy_ev'], 8.2+EV*(f @ band.final_frequency-i @ band.frequency))
    assert_allclose(data['weight'], data['fc_weight']+data['interference']+data['quadratic'],
                    atol=1.e-15)
    assert data['interference'].min() < 0 < data['interference'].max()
    assert data['missing_weight'] > 0
    # Flip one initial and both final modes. The operator follows the initial axes.
    if j is not None:
        flip = np.diag([-1., 1.])
        op[1] *= -1
        flipped = replace(band, displacement=flip @ band.displacement,
                          duschinsky=-flip @ j, dyson_gram=op @ op.T)
        other = flipped.lines(6, temperature=435., max_initial=4)
        assert_allclose(other['weight'], data['weight'], atol=1.e-15)


def test_poisson_and_ea_reflection():
    k = 1.25
    band = Band('ea', [1265.], [k], -2.51, 1.944)
    data = band.lines(32)
    m = np.arange(33)
    hr = .5*k*k
    assert_allclose(data['fc_amplitude'], (-k/np.sqrt(2.))**m*np.exp(-hr/2)/np.sqrt(factorial(m)))
    assert_allclose(data['weight'], 1.944*np.exp(-hr)*hr**m/factorial(m))
    assert data['missing_weight'] < 1.e-14
    assert data['energy_ev'][0] < 0. < data['energy_ev'][-1]
    affinity = band.lines(32, axis='affinity')
    assert_allclose(affinity['energy_ev'], -data['energy_ev'])
    assert_allclose(affinity['weight'], data['weight'])
    assert_allclose(affinity['energy_ev'], 2.51-EV*1265*m)
    # An exothermic attachment has positive affinity. The sign is never forced.
    assert replace(band, e00_ev=.5).lines(0, axis='affinity')['energy_ev'][0] == -.5


def test_high_hot_bands_against_associated_laguerre():
    # One-axis forward propagation can lose even leading digits for
    # excited initial levels. Use both signs and unequal cutoffs here.
    for k in (8., -4.5):
        line = Band('ip', [110.], [k], 7., 1.).lines(80, max_initial=70, temperature=820.)
        i, f = line['initial_quanta'][:, 0], line['final_quanta'][:, 0]
        low, high = np.minimum(i, f), np.maximum(i, f)
        h = .5*k*k
        log = .5*(-h+(high-low)*np.log(h)+gammaln(low+1)-gammaln(high+1))
        sign = (np.sign(k)*np.where(f > i, -1., 1.))**(high-low)
        ref = sign*np.exp(log)*eval_genlaguerre(low, high-low, h)
        assert_allclose(line['fc_amplitude'], ref, atol=2.e-14, rtol=0.)


def test_high_hot_bands_against_direct_quadrature():
    k = 8.
    g, f = 1400., 840.
    b = Band('ea', [g], [k], -.46, 1., final_frequency=[f], dyson_gram=np.eye(2))
    lines = b.lines(40, max_initial=40, temperature=780.)
    x = np.sqrt(g/f)
    h = x*x+1.
    nodes, weights = roots_hermite(96)
    y = np.sqrt(2./h)*nodes-x*k/h
    z = x*y+k
    prefactor = np.sqrt(2.*x/(h*np.pi))*np.exp(-.5*k*k/h)
    q = np.arange(41)[:, None]
    norms = np.sqrt(2.**q*factorial(q))
    left, right = eval_hermite(q, z)/norms, eval_hermite(q, y)/norms
    ref = prefactor*(left*weights @ right.T)
    insert = prefactor*(left*(z*weights) @ right.T)
    assert_allclose(lines['fc_amplitude'], ref.ravel(), atol=2.e-13, rtol=0.)
    assert_allclose(lines['coordinate_amplitude'][:, 0], insert.ravel(), atol=2.e-12, rtol=0.)


def test_hot_bands_and_dark_operator():
    band = Band('cvs-ip', [500.], [0.], 539., .85, channel='beta')
    out = band.lines(4, temperature=605., max_initial=4)
    assert out['sector'] == 'cvs-ip' and out['channel'] == 'beta'
    assert out['pole_strength'] == .85 and out['temperature'] == 605.
    q = np.exp(-500./(KT*605.))
    assert_allclose(out['fc_factor'].reshape(5, 5), np.eye(5))
    assert_allclose(out['initial_probability'], 1.-q**5)
    assert_allclose(out['missing_weight'], .85*q**5)
    dark = replace(band, pole_strength=0., dyson_gram=np.diag([0., .12]))
    assert_allclose(dark.lines(3)['weight'], [0., .06, 0., 0.])
    thermal = dark.lines(60, temperature=605., max_initial=59)
    assert_allclose(thermal['weight'].sum(), .12*(.5+q/(1.-q)), atol=1.e-13)
    assert thermal['missing_weight'] < 1.e-13


def test_very_weak_poles_and_derivative_scaling():
    # Direct diagonalization of this rank-one matrix can inflate the 0-0
    # weight from 1.e-80 to 2.85e-48 through cancellation in the null space.
    d = np.array([1.e-40, .01, .05])
    band = Band('ip', [250., 520.], [0., 0.], 6., d[0]**2, dyson_gram=np.outer(d, d))
    lines = band.lines(1)
    assert_allclose(lines['weight'], d*d*[1., .5, .5], atol=0., rtol=2.e-14)
    assert_allclose(lines['weight'].sum(), lines['total_weight'], atol=0., rtol=2.e-14)
    with pytest.raises(ValueError, match='pole strength'):
        replace(band, pole_strength=0.)
    with pytest.raises(ValueError, match='zero inner products'):
        replace(band, dyson_gram=[[d[0]**2, 0., 0.], [0., 0., 1.e-13], [0., 1.e-13, 1.]])
    huge = replace(band, dyson_gram=np.diag([d[0]**2, 1.e308, 1.e308]))
    with pytest.raises(ArithmeticError, match='nonfinite thermal weight'):
        huge.lines(1, temperature=700., max_initial=1)


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('linear', [False, True])
@pytest.mark.parametrize('widths', [(.019, 0.), (0., .028), (.02, .011)])
def test_thermal_profiles_from_lines(mixed, linear, widths):
    op = np.array([[.7, .35], [.15, .2], [.1, -.21]])
    band = Band('ea', [1022., 1380.], [-.5, .25], -1.4, op[0] @ op[0],
                final_frequency=[945., 1520.] if mixed else None,
                duschinsky=[[.96, -.28], [.28, .96]] if mixed else None,
                dyson_gram=op @ op.T if linear else None)
    gamma, sigma = widths
    temperature = 210.
    line = band.lines(27, temperature=temperature, max_initial=6, axis='affinity')
    assert line['missing_weight'] < 1.e-11
    grid = np.array([.83, .91, 1.103, 1.21, 1.338, 1.4, 1.426, 1.57, 1.63])
    options = dict(temperature=temperature, gamma_ev=gamma, sigma_ev=sigma)
    spec = band.spectrum(grid, axis='affinity', **options)
    assert spec['sector'] == 'ea' and spec['axis'] == 'affinity'
    signed = band.spectrum(-grid[::-1], **options)
    assert_allclose(spec['density'], signed['density'][::-1])
    assert_allclose(spec['integrated_weight'], signed['integrated_weight'])
    assert_allclose(spec['total_weight'], line['total_weight'])
    diff = grid[:, None] - line['energy_ev']
    shape = voigt_profile(diff, sigma, gamma)
    for intensity, strength in [('density', 'weight'), ('fc_density', 'fc_weight')]:
        assert_allclose(spec[intensity], shape @ line[strength], atol=2.e-10, rtol=0.)
    if not sigma or not gamma:
        cdf = np.arctan(diff/gamma)/np.pi if gamma else .5*erf(diff/(np.sqrt(2.)*sigma))
        area = (cdf[-1]-cdf[0]) @ line['weight']
        assert_allclose(spec['integrated_weight'], area, atol=2.e-11, rtol=0.)
    assert 0. < spec['integrated_weight'] <= spec['total_weight']+1.e-12


def test_input_and_size_guards():
    b = Band('ip', [110., 732.], [.1, -.9], 0., .88)
    for options in [dict(pole_strength=-1.), dict(e00_ev=np.nan), dict(frequency=[0., 5.]),
                    dict(channel='singlet'), dict(sector='ee'), dict(duschinsky=np.zeros((2, 2))),
                    dict(dyson_gram=np.eye(3)), dict(dyson_gram=np.diag([.88, -.3, .2])),
                    dict(dyson_gram=[[.88, 0., 0.], [.1, 0., 0.], [0., 0., .5]])]:
        with pytest.raises(ValueError):
            replace(b, **options)
    for options in [dict(temperature=20.), dict(temperature=-1.), dict(max_initial=-1),
                    dict(max_final=.1), dict(axis='affinity'), dict(max_lines=True)]:
        with pytest.raises(ValueError):
            b.lines(**options)
    with pytest.raises(MemoryError):
        b.lines(750, max_initial=30)
    with pytest.raises(MemoryError):
        b.lines(2, max_lines=5)
    for grid in ([2., -1.], [1.], [0., 0.], [0., np.inf]):
        with pytest.raises(ValueError):
            b.spectrum(grid)
    with pytest.raises(ValueError):
        b.spectrum([-1., .1], gamma_ev=0.)
    with pytest.raises(ValueError):
        b.spectrum([-1., .1], backend='automatic')
    with pytest.raises(ArithmeticError):
        replace(b, displacement=[100., 0.]).lines()


def test_huh_formic_acid_photoelectron_factors():
    """Huh et al., arXiv:1412.8427, Eqs. A8–A9 and Table A.1, a' block."""
    g = np.array([3765.2386, 3088.1826, 1825.1799, 1416.9512, 1326.4684, 1137.0490, 629.7144])
    f = np.array([3629.9472, 3064.9143, 1566.4602, 1399.6554, 1215.3421, 1190.9077, 496.2845])
    u = np.array([[.9934, .0144, .0153, .0286, .0638, .0751, -.0428],
                  [-.0149, .9931, .0742, .0769, -.0361, -.0025, .0173],
                  [-.0119, -.0916, .8423, .1799, -.3857, .3074, .0801],
                  [.0381, .0409, -.3403, -.5231, -.6679, .3848, .1142],
                  [-.0413, -.0342, -.4004, .7636, -.1036, .4838, .0941],
                  [.0908, -.0418, -.0907, .3151, -.5900, -.7193, .1304],
                  [-.0325, .0050, -.0206, .0694, -.2018, .0173, -.9759]])
    delta = np.array([.2254, .1469, 1.5599, -.3784, .4553, -.3439, .0618])
    # The published map points from initial to final. Invert both its
    # linear part and its offset at the precision of the printed numbers.
    j = np.linalg.inv(u)
    k = -np.sqrt(g)*(j @ (delta/np.sqrt(f)))
    band = Band('ip', g, k, 0., 1., final_frequency=f, duschinsky=j)
    lines = band.lines(5)
    factors = {tuple(np.repeat(np.arange(1, 8), n)): w for n, w in
               zip(lines['final_quanta'], lines['fc_factor']) if w >= .01}
    reference = {(): .2152, (3,): .2717, (3, 3): .1649, (3, 3, 3): .0640,
                 (3, 3, 3, 3): .0178, (3, 4): .0211, (3, 5): .0281,
                 (3, 6): .0145, (3, 3, 5): .0237, (3, 3, 3, 5): .0123,
                 (4,): .0242, (5,): .0153, (6,): .0112}
    assert factors.keys() == reference.keys()
    for key, expected in reference.items():
        assert_allclose(factors[key], expected, atol=5.e-5, rtol=0.)
