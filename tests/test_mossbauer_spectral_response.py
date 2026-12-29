"""Full-profile 57Fe derivatives, including exact nuclear level degeneracies."""
import numpy as np
import pytest
from scipy.special import voigt_profile

from electrolites import mossbauer as mb
from electrolites._mossbauer_spectral_response import _profile


V = np.array([[.21, -.46, .1], [-.46, -.7, -.25], [.1, -.25, .49]])
B = np.array([-.4, 2., -6.8])
Z = np.zeros(3)
BEAM = dict(direction=[0., 0., 1.], polarization=np.array([1., 1j, 0.])/np.sqrt(2.))
GRID = np.linspace(-6., 6., 413)


def _sample(v=V, field=B):
    rng = np.random.default_rng(4122)
    dv = rng.normal(size=(2, 3, 3))
    dv += dv.transpose(0, 2, 1)
    dv -= np.eye(3)*dv.trace(axis1=1, axis2=2)[:, None, None]/3
    return dict(V=v, field_t=field, isomer_shift_mm_s=.2, dV=dv,
                d_field_t=rng.normal(size=(2, 3)), d_isomer_shift_mm_s=np.array([.14, -.42]))


def _perturb(row, k, h):
    return dict(V=row['V']+h*row['dV'][k], field_t=row['field_t']+h*row['d_field_t'][k],
                isomer_shift_mm_s=row['isomer_shift_mm_s']+h*row['d_isomer_shift_mm_s'][k])


@pytest.mark.parametrize('v,b,geometry,widths', [
    (V, B, {}, {}),
    (V, B, dict(temperature=0., **BEAM), dict(fwhm_mm_s=0., gaussian_fwhm_mm_s=.21)),
    (V, B, dict(temperature=.00042, **BEAM), dict(gaussian_fwhm_mm_s=.12)),
    (V, B, dict(temperature=.00042, applied_field_t=[2., 1., -1.], order=5, **BEAM), {}),
    (V, B, dict(applied_field_t=[0., 3., 1.], order=4), dict(gaussian_fwhm_mm_s=.01)),
    (V, Z, dict(temperature=.003, **BEAM), {}),
    (V, Z, dict(direction=[0., 1., 0.]), dict(gaussian_fwhm_mm_s=.19)),
    (V*0, Z, dict(temperature=.0001, **BEAM), {}),
    (V*0, Z, dict(applied_field_t=Z, order=3), {}),
    (np.diag([-1., 1., 0.]), Z, {}, {}),
    (V, 1.e-10*B, dict(temperature=.02, **BEAM), {}),
])
def test_full_profile(v, b, geometry, widths):
    def numerical(row):
        fn = mb.powder if 'applied_field_t' in geometry else mb.lines
        lines = fn(row, **geometry)
        return np.r_[mb.spectrum(lines, GRID, **widths), lines['area']]

    site = _sample(v, b)
    r = mb.spectrum_gradient(site, GRID, **geometry, **widths)
    np.testing.assert_allclose(np.r_[r['intensity'], r['area']], numerical(site),
                               atol=1.e-10, rtol=1.e-10)
    for k in (0, 1):
        def diff(h):
            plus, minus = (numerical(_perturb(site, k, t)) for t in (h, -h))
            return (plus-minus)/(2*h)
        fd = (4*diff(2.e-5)-diff(4.e-5))/3
        np.testing.assert_allclose(np.r_[r['derivative'][k], r['d_area'][k]], fd,
                                   atol=2.e-7, rtol=1.e-7)


def test_center_widths_and_tail_accuracy():
    for sigma, gamma in [(1.e-12, .1), (.13, 0.), (0., .1), (.13, .1), (.015, .04)]:
        x = np.r_[np.linspace(-.6, .6, 214), 5., 10., 100.]
        a, slope = _profile(x, sigma, gamma)
        h = 1.e-6
        df = (voigt_profile(x-h, sigma, gamma)-voigt_profile(x+h, sigma, gamma))/(2*h)
        np.testing.assert_allclose(slope, df, atol=2.e-8, rtol=5.e-8)
        if sigma < 1.e-10:
            np.testing.assert_allclose(slope, 2*x*a/(x*x+gamma**2), rtol=1.e-11)


def test_zero_field_doublet_and_fixed_overrides():
    site = _sample()
    dv = site['dV']
    r = mb.spectrum_gradient(site, GRID, field_t=Z, shift_mm_s=0., temperature=0.)
    gap = mb.quadrupole_gradient(V, dv)['d_abs_dEQ_mm_s']
    c = mb.quadrupole(V)['abs_dEQ_mm_s']/2
    _, deriv = _profile(GRID-np.array([[-c], [c]]), 0., .097)
    np.testing.assert_allclose(r['derivative'], .25*gap[:, None]*(deriv[1]-deriv[0]),
                               rtol=1.e-11, atol=1.e-11)
    a = mb.spectrum_gradient(dict(V=V, dV=dv[0]), GRID, shift_mm_s=0.)
    assert a['d_area'].shape == ()
    np.testing.assert_allclose(a['derivative'], r['derivative'][0])
    pair = _sample(field=Z)
    pair['dV'] = dv.reshape(1, 2, 3, 3)
    pair['d_field_t'] = np.zeros((1, 2, 3))
    pair['d_isomer_shift_mm_s'] = np.zeros((1, 2))
    b = mb.spectrum_gradient(pair, GRID+.2)
    np.testing.assert_allclose(b['derivative'][0], r['derivative'], atol=1.e-12)


def test_response_guards():
    site = _sample(field=Z)
    with pytest.raises(ValueError, match='ground degeneracy'):
        mb.spectrum_gradient(site, GRID, temperature=0.)
    with pytest.raises(ValueError, match='uncalibrated'):
        mb.spectrum_gradient(dict(V=V, dV=V), GRID)
    for bad in (dict(dV=V.ravel()), dict(dV=[V*1j]), dict(dV=site['dV']+np.nan),
                dict(d_field_t=Z), dict(d_isomer_shift_mm_s=[0.])):
        with pytest.raises(ValueError):
            mb.spectrum_gradient({**site, **bad}, GRID)
    for bad in (dict(temperature=-1), dict(gaussian_fwhm_mm_s=-1),
                dict(order=0, applied_field_t=B), dict(polarization=Z)):
        with pytest.raises(ValueError):
            mb.spectrum_gradient(site, GRID, **bad)
    with pytest.raises(ValueError):
        mb.spectrum_gradient(V, GRID)
