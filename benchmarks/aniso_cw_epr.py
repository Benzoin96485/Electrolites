"""Line energies from ORCA 7 archives and hemin polarization measurements.

Run python -m benchmarks.aniso_cw_epr. See docs/M3_ANISO_CW_EPR.md.
"""
import json

import numpy as np
from scipy.special import roots_legendre, softmax

from benchmarks.aniso_zeem import DATA, model, replay
from electrolites import aniso, aniso_cw_epr as cw


def hemin():
    """Axial S=5/2 parameters from Nehrkorn et al., JPCB 2015, Fig. 5."""
    s = aniso._spin(2.5)
    e = 6.93*s[2].diagonal().real**2
    order = np.argsort(e)
    spin = s[:, order][:, :, order]
    g = np.array([1.95, 1.95, 2.05])
    return aniso.SpinOrbitModel(e[order], spin, (g-aniso.GE)[:, None, None]*spin)


def native(temperature=4.5):
    """All ordered-up pairs, including dark transitions, at the actual fields."""
    raw = json.loads(DATA.read_text())
    archive, co = replay()
    if archive['sha256'] != raw['sha256']:
        raise ValueError('different cobalt inputs')
    for name in ('unit', 'cobalt', 'cut'):
        row = raw['cases'][name]
        system = model(archive['cobalt'] if name == 'cobalt' else co).truncated(row['ncut'])
        i, j = np.triu_indices(row['ncut'], 1)
        count = 0
        gap, pop = 0., 0.
        for n, levels in zip(row['directions'], row['energies'], strict=True):
            for field, e in zip(row['fields'], np.array(levels), strict=True):
                lines = cw.lines(system, field, temperature, orientation=n)
                np.testing.assert_array_equal(lines.initial, i)
                np.testing.assert_array_equal(lines.final, j)
                p = softmax(-e/(aniso.KB_CM*temperature))
                gap = max(gap, abs(lines.frequency_ghz-(e[j]-e[i])*cw.GHZ_PER_CM).max())
                pop = max(pop, abs(lines.population_difference-(p[i]-p[j])).max())
                count += len(i)
        yield name, count, gap, pop


def axial_limit(order=160, hwhm_ghz=12.):
    """Independent one-dimensional orientation quadrature on the hemisphere."""
    x, w = roots_legendre(order)
    system = hemin()
    y = np.zeros((2, 2))
    for z, weight in zip(.5*(x+1), .5*w):
        n = [np.sqrt(1-z*z), 0., z]
        for i, pol in enumerate(('parallel', 'transverse')):
            lines = cw.lines(system, 7.5, 2., orientation=n, polarization=pol)
            f = np.array([458., 845.])[:, None]
            nu = lines.frequency_ghz

            def peak(delta):
                return hwhm_ghz/np.pi/(delta**2+hwhm_ghz**2)

            y[i] += weight*(peak(f-nu)-peak(f+nu)) @ lines.weight_mu_b2
    return y


def powder(order, hwhm_ghz=12.):
    return np.array([cw.spectrum(hemin(), 7.5, [458., 845.], 2., hwhm_ghz=hwhm_ghz,
                                 polarization=pol, order=order, derivative=False).absorption
                     for pol in ('parallel', 'transverse')])


if __name__ == '__main__':
    for key, count, gap, population in native():
        print(f'{key}: {count} gaps, max errors {gap:.9g} GHz and {population:.9g} in p_i-p_j')
    for angle in (0., 30., 45., 60., 90.):
        result = cw.lines(hemin(), 7.5, 2., orientation=[1., 0., 0.], polarization=angle)
        print('hemin', angle, result.frequency_ghz[:2], result.weight_mu_b2[:2])
    for gamma in (6., 12., 24.):
        ref = axial_limit(640, gamma)
        print('HWHM', gamma, 'GHz, Gauss-Legendre 640', ref.ravel())
        print('Gauss-Legendre 320 vs 640 max error', abs(axial_limit(320, gamma)-ref).max())
        for order in (29, 53, 77, 131):
            value = powder(order, gamma)
            print(order, value.ravel(), 'max error', abs(value-ref).max())
