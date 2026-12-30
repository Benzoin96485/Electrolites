"""Independent Doppler, Voigt and area controls, without querying a line database.

python -m benchmarks.rotor_profile [--hapi] [--water] [--gpu]
The optional HAPI comparison uses hitran-api 1.3.0.0 in the Python path.
"""
import argparse

import numpy as np
from scipy.constants import atmosphere, atomic_mass, Boltzmann, c
from scipy.integrate import quad
from scipy.special import voigt_profile

from benchmarks.rotor_band import field
from benchmarks.rotor_lte import ocs_lines
from electrolites import rotor_lines, rotor_lte, rotor_profile as rp

MASS = 15.99491462+2*1.007825032


def quadrature():
    """A Doppler-dominated bin missed by a fixed real Gauss-Hermite rule."""
    # A unit strength and a bin 0.02 standard deviations wide, centred on
    # the line. The HWHM is one millionth of the Doppler standard deviation.
    x, t = 1600., 296.
    s = x*np.sqrt(Boltzmann*t/(MASS*atomic_mass))/c
    g = s*1.e-6
    edges = x+s*np.array([-.01, .01])
    p = rp.broaden([x], [1.], t, mass_u=MASS, gamma=g, edges=edges)
    lo, hi = edges-x
    direct = quad(lambda q: voigt_profile(q, s, g), lo, hi, epsabs=1.e-15)[0]
    # Independent real Gauss-Hermite convolution with analytic Lorentz bins.
    nodes, weights = np.polynomial.hermite.hermgauss(30)
    a = np.sqrt(2.)*s*nodes
    simple = weights @ (np.arctan((hi-a)/g)-np.arctan((lo-a)/g))/np.pi**1.5
    return p['bin_area'][0], direct, simple


def hapi_check():
    """HAPI low-level routines in isolation, without data downloads."""
    import hapi

    nu, t, g, shift = 1600., 296., .05, .017
    x = np.linspace(nu-1., nu+1., 10001)
    column = 1.e25  # 10^18 cm^-3, path 10 m
    line = 1.e-22  # cm/molecule
    d = rp.broaden([nu], [line], t, mass_u=MASS, grid=x, gamma=g, shift=shift,
                   column_m2=column)
    a = rp.broaden([nu], [line], 0., mass_u=MASS, grid=x, gamma=g, shift=shift)
    s = d['sigma'][0]
    h = np.sqrt(2.*np.log(2.))*s
    v = hapi.PROFILE_VOIGT(nu, h, g, shift, x)
    l = hapi.PROFILE_LORENTZ(nu, g, shift, x)
    flipped = hapi.PROFILE_LORENTZ(nu, g, -shift, x)
    _, tr = hapi.transmittanceSpectrum(x, line*v*1.e18, Environment={'l': 1000.})
    # Independent Gaussian velocity integration at the shifted centre.
    integral = quad(lambda y: np.exp(-.5*y*y)/(1.+(s*y/g)**2), -np.inf, np.inf,
                    epsabs=1.e-13, epsrel=1.e-13)[0]/(np.pi*g*np.sqrt(2.*np.pi))
    # Large-argument rational expression of HAPI 1.3.0.0 hum1_wei
    # evaluated at its centre, where |x|+y = gamma/(sqrt(2) sigma).
    rational = 1./(np.pi*g*(1.+(s/g)**2))
    hwhm = hapi.calculate_parameter_GammaD(None, dict(Diluent={}, T=t, p=1., molec_id=1,
                                                    local_iso_id=1, nu=nu))
    print('HAPI version', hapi.HAPI_VERSION, 'CPF', hapi.VARIABLES['CPF'].__name__)
    print('HWHM, input-mass SI, HAPI H2O (cm^-1)', h, hwhm)
    print('shifted centres, calculated, HAPI Voigt, HAPI Lorentz (cm^-1)',
          x[d['cross_section'].argmax()], x[v.argmax()], x[l.argmax()])
    print('Lorentz relative to peak with +shift, -shift',
          *(abs(a['cross_section']/line-r).max()/l.max() for r in (l, flipped)))
    print('scaled gamma', g/(np.sqrt(2.)*s))
    print('peak, calculated, direct integral, HAPI, large-argument formula',
          d['cross_section'].max()/line, integral, v.max(), rational)
    print('max Voigt error relative to HAPI peak', abs(v-d['cross_section']/line).max()/v.max())
    print('max transmission difference', abs(tr-d['transmission']).max())
    np.testing.assert_allclose(d['cross_section'].max()/line, integral, rtol=2.e-13)
    if hapi.HAPI_VERSION == '1.3.0.0':
        np.testing.assert_allclose(v.max(), rational, rtol=2.e-13)
        np.testing.assert_allclose(a['cross_section']/line, flipped, rtol=2.e-12)


def compare(calculate, gpu):
    d = calculate('cpu')
    if gpu:
        z = calculate('gpu')
        for name in ('cross_section', 'components', 'line_fraction', 'transmission',
                     'mean_transmission', 'mean_absorptance', 'equivalent_width'):
            if name in d:
                peak = abs(d[name]).max()
                error = abs(z[name]-d[name]).max()/peak
                print('CPU/GPU', name, 'max difference relative to peak', error)
                assert error < 2.e-11
    return d


def ocs(gpu):
    # CDMS ground-vibration normalization and dipole, no collisional width.
    lines = ocs_lines()
    nu = lines['wavenumber']
    edges = np.r_[0., .5*(nu[1:]+nu[:-1]), 2*nu[-1]]
    d = compare(lambda b: rp.spectrum(lines, 300., partition=1028.6544, mass_u=59.966986,
                                     edges=edges, components=True, backend=b), gpu)
    np.testing.assert_allclose(d['line_fraction'], 1., atol=2.e-14, rtol=0.)
    np.testing.assert_allclose(d['bin_area'], d['intensity'], atol=0., rtol=2.e-14)
    print('OCS sum of first ten Doppler areas (cm/molecule)', d['bin_area'].sum())


def water_check(gpu):
    # Electronic input is identical on both paths, to isolate convolution
    # errors. The force-field comparison itself is in benchmarks.rotor_lte.
    ff = field('h2o')
    spin = rotor_lte.water_pair(ff, electronic_parity=1)
    lines = rotor_lines.fundamental(ff, 0, 2, exchange_axis=spin.exchange_axis,
                                    strength_tol=1.e-10)
    x = lines['wavenumber']
    low = np.flatnonzero(lines['lower'] == 0).item()
    t = np.array([5., 20.])
    column = 1.e20
    grid = x[low]+np.linspace(-.015, .015, 4099)
    # Resolve the whole band with extra edges close to every transition.
    edges = np.unique(np.r_[x.min()-10., x-1.e-4, x, x+.002, grid, x.max()+10.])
    args = dict(spin=spin, partition='model', mass_u=MASS, column_m2=column, components=True)
    for width in (0., .0001, .003):
        print('H2O bending band, HWHM (cm^-1)', width, 'lines', len(x))
        d = compare(lambda b: rp.spectrum(lines, t, edges=edges, gamma=width, backend=b,
                                         **args), gpu)
        p = compare(lambda b: rp.spectrum(lines, t, grid=grid, gamma=width, backend=b,
                                         **args), gpu)
        # A coarse detector bin centred on the ground-state transition.
        # Keep neighbouring bins to include the rest of the band.
        coarse = np.array([edges[0], x[low]-.05, x[low]+.05, edges[-1]])
        bins = rp.spectrum(lines, t, edges=coarse, gamma=width, **args)
        signal = compare(lambda b: rp.bin_transmission(bins, backend=b), gpu)
        areas = d['components'] @ np.diff(edges)
        expected = d['line_fraction']*d['intensity']
        np.testing.assert_allclose(areas, expected, rtol=5.e-13, atol=0.)
        err = abs(areas-expected).max()/expected.max()
        print('maximum area residual relative to peak', err)
        for k in range(len(t)):
            print('T, centre, sigma, fraction, total area, minimum transmission',
                  t[k], x[low], p['sigma'][k, low], d['line_fraction'][k, low],
                  d['bin_area'][k].sum(), p['transmission'][k].min())
            print('mean T, exp(-mean depth), equivalent width, panels',
                  signal['mean_transmission'][k, 1], np.exp(-bins['mean_optical_depth'][k, 1]),
                  signal['equivalent_width'][k], signal['panels'][k])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--hapi', action='store_true')
    parser.add_argument('--water', action='store_true')
    args = parser.parse_args()
    print('narrow bin integral, calculated, point quadrature, 30-node Hermite', *quadrature())
    # ExoCross Fig. 6, one bar reference pressure. Convert the published
    # width coefficient to cm^-1/atm and supply pressures in Pa.
    width = rp.air_self([5000.]*3, [1.e-15, 1.e5, 1.e6], gamma_air=.0709*atmosphere/1.e5,
                        n_air=.5)
    print('5000 K gamma at 1e-20, 1, 10 bar (cm^-1)', width['gamma'].ravel())
    ocs(args.gpu)
    if args.hapi:
        hapi_check()
    if args.water:
        water_check(args.gpu)


if __name__ == '__main__':
    main()
