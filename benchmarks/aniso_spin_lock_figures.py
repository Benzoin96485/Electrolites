"""Reconstruct vector data in arXiv:1210.1443 and check the stated models."""
import re

import numpy as np
from scipy.optimize import brentq, curve_fit
from scipy.special import roots_hermitenorm

from benchmarks.aniso_spin_lock import NUTATION, SETTINGS, SLOPE, width
from electrolites.aniso_spin_lock import coherent, quasistatic, relaxation


def _form(doc, page, child):
    outer = doc.pages[page-1]['/Resources']['/XObject'][f'/Im{page+2}']
    inner = outer['/Resources']['/XObject'][f'/Im{child}']
    return ' '.join(inner.get_data().decode('latin1').split())


def _dots(s):
    # First point of the quarter-circle arc is on the positive x side.
    # Its y and the next cardinal point's x give the center. Count fills only.
    circles = (r'[\d.]+ ([\d.]+) m (?:[\d.]+ ){4}([\d.]+) [\d.]+ c '
               r'(?:(?:[\d.]+ ){6}c ){3}f')
    return np.array(re.findall(circles, s), float)[:, ::-1]


def _lines(s):
    paths = re.findall(r'([\d.]+) ([\d.]+) m ((?:[\d.]+ [\d.]+ l ){10,})', s)
    return [np.array([(x, y)]+re.findall(r'([\d.]+) ([\d.]+) l', path), float)
            for x, y, path in paths]


def _rms(y):
    return np.sqrt(np.mean(y**2))


def oscillations(s):
    def model(t, amplitude, f, decay):
        # The plotted curve extends slightly left of the origin.
        # The Gaussian cosine has an even continuation to negative t.
        return amplitude*quasistatic(abs(t), f, 1./(2*np.pi*decay))

    dots = _dots(s)
    line, = _lines(s)
    result = {}
    for tag, array in [('markers', dots), ('solid', line)]:
        x, y = array.T
        t = (x-55.925)*60./(457.479-55.925)
        prob = (y-50.947)*.6/(163.673-50.947)
        fit, _ = curve_fit(model, t, prob, p0=(.56, NUTATION, 28.))
        # Eq. 25 printed with T, and the dimensionally consistent T^2.
        printed = model(t, .56, NUTATION, np.sqrt(28.))
        gaussian = model(t, .56, NUTATION, 28.)
        print('Fig. 2', tag, len(t), 'fit', fit, 'RMS literal / T squared / refit',
              _rms(prob-printed), _rms(prob-gaussian), _rms(prob-model(t, *fit)))
        result['fig2_'+tag] = np.stack([t, prob, printed, gaussian, model(t, *fit)])
    return result


def _fwhm(xy):
    def gaussian(x, baseline, amplitude, center, fwhm):
        return baseline+amplitude*np.exp(-4.*np.log(2.)*((x-center)/fwhm)**2)

    x, y = xy.T
    fit, _ = curve_fit(gaussian, x, y, p0=(min(y), np.ptp(y), x[y.argmax()], 10.))
    # Within-panel widths only. The stacked axes have horizontal offsets.
    return abs(fit[-1])*100./(305.53-232.711)


def _esr(pts):
    f = 3225.+(pts[:, 0]-100.972)*5./(163.743-100.972)
    y = pts[:, 1]

    def gaussian(x, base, sigma, a, b, c, u, v, w):
        return base-sum(height*np.exp(-.5*((x-center)/sigma)**2)
                        for height, center in [(a, u), (b, v), (c, w)])

    fit, _ = curve_fit(gaussian, f, y, p0=(300., .35, 60., 45., 30., 3226., 3228.2, 3230.4))
    print('Fig. 3a', len(y), 'MHz centers / pooled sigma', fit[5:], fit[1])

    def upper(angle):
        # Spin-1 axial ZFS in the |+1>,|0>,|-1> basis.
        x = .017*SLOPE*np.sin(angle)/np.sqrt(2.)
        z = .017*SLOPE*np.cos(angle)
        return np.ptp(np.linalg.eigvalsh([[2870.+z, x, 0.], [x, 0., x], [0., x, 2870.-z]]))

    tilt = brentq(lambda a: upper(a)-fit[6], 0., np.pi/2)
    print('pure axial MHz, matching axial field mT or matching tilt at 17 mT (deg)',
          upper(0.), (fit[6]-2870.)*1.e3/SLOPE, np.rad2deg(tilt))
    return np.stack([f, y, gaussian(f, *fit)]), fit[1]


def _width_resolution(points, scan, values):
    """Profile the unknown horizontal and vertical offsets of each stack."""
    x = (points[:, 0]-points[points[:, 1].argmax(), 0])*100./(305.53-232.711)
    y = points[:, 1]-np.mean(points[:, 1])
    offsets = x[None, :]-np.linspace(-7., 7., 1401)[:, None]

    def rms(profile):
        centered = profile-profile.mean(axis=1, keepdims=True)
        height = np.maximum(centered @ y/np.sum(centered**2, axis=1), 0.)
        return np.min(np.mean((y-height[:, None]*centered)**2, axis=1)**.5)

    # Search only one marker spacing either side of the tallest marker.
    # Stacked traces have arbitrary offsets and no numerical y calibration.
    physical = np.interp(offsets, (scan-7.5)*1.e3, values, left=0., right=0.)
    widths = np.arange(2., 16.01, .25)
    errors = [rms(np.exp(-4.*np.log(2.)*(offsets/w)**2)) for w in widths]
    print('median spacing kHz, graphical RMS static / Gaussian 4, 7, 11 kHz',
          np.median(np.diff(x)), rms(physical), *[errors[i] for i in (8, 20, 36)])
    return np.stack([widths, errors])


def spectra(s):
    dots = _dots(s)
    if len(dots) != 910:
        raise ValueError('expected the preprint Fig. 3 markers')
    raw = dots[1:701]
    rabi = (raw[:, 0]-41.187)*11./(434.583-41.187)
    p = (raw[:, 1]-49.02)*.1/(75.345-49.02)
    for center in (6.2, 7.38, 7.55):
        use = abs(rabi-center) < .075
        print('Fig. 3b local maximum MHz, probability', rabi[use][p[use].argmax()], max(p[use]))
    esr, sigma = _esr(dots[789:908])
    result = dict(fig3a=esr, fig3b=np.stack([rabi, p]))
    paths = _lines(s)
    widths = []
    split = [701, 710, 719, 737, 753, 771, 789]
    for (field, t), i, j, k in zip(SETTINGS, split[:-1], split[1:], [2, 6, 5, 4, 3, 1], strict=True):
        points = dots[i:j]
        result[f'fig3c_{field:g}'] = points
        result[f'fig3c_{field:g}_solid'] = paths[k]
        row = [field, t, _fwhm(points), _fwhm(paths[k]), width(field*1.e-9*SLOPE, t)*1.e3]
        print('Fig. 3c nT / µs / FWHM kHz markers, solid, coherent', *row)
        widths.append(row)
    result['widths'] = np.array(widths)
    # Independently average Eq. 1 over the measured ESR width, with zero
    # mean detuning for the selected line. Do not assume a Gaussian RF line.
    from scipy.special import roots_legendre
    scan = np.linspace(7.36, 7.64, 5601)
    for field, t in SETTINGS[-2:]:
        def broadened(n):
            x, w = roots_legendre(n)
            z = 4.*(x+1.)
            weights = 8.*w*np.exp(-.5*z**2)/np.sqrt(2*np.pi)
            return sum(a*coherent(t, scan, 7.5, field*1.e-9*SLOPE, detuning_mhz=d*sigma)
                       for d, a in zip(z, weights, strict=True))

        values = broadened(768)
        error = max(abs(values-broadened(1536)))
        k = values.argmax()
        # Interpolate the nearest half-height crossings around the global maximum.
        h = .5*values[k]
        below = np.flatnonzero(values < h)
        lo = below[below < k][-1]
        hi = below[below > k][0]
        left = np.interp(h, values[[lo, lo+1]], scan[[lo, lo+1]])
        right = np.interp(h, values[[hi, hi-1]], scan[[hi, hi-1]])
        print('Fig. 3c static broadening nT, MHz peak, width kHz, quadrature delta',
              field, scan[k], (right-left)*1.e3, error)
        result[f'broadened_{field:g}'] = np.stack([scan, values])
        points = result[f'fig3c_{field:g}']
        result[f'profile_{field:g}'] = _width_resolution(points, scan, values)
        check = coherent(t, scan[::50], 7.5, field*1.e-9*SLOPE, sigma_mhz=sigma)
        print('adaptive / independent quadrature delta', max(abs(values[::50]-check)))
    return result


def hyperfine(s):
    dots = _dots(s)
    if len(dots) != 981:
        raise ValueError('expected the preprint Fig. 4 markers')
    result = {}
    # Three reconstructed spectra in c, bottom (red) through top (blue).
    for start, delta, sublevel in [(561, 3.9, 1), (701, 1.7, 0), (841, -.5, -1)]:
        x, y = dots[start:start+140].T
        rabi = 8.+(x-535.036)*1.5/(535.036-435.953)
        rows = [rabi, y]
        for q in [1.3e-6*SLOPE, NUTATION]:
            def predict(n):
                return coherent(15., rabi, 8., q, detuning_mhz=delta, sigma_mhz=.35, nodes=n)

            fixed = coherent(15., rabi, 8., q, detuning_mhz=delta,
                             sigma_mhz=.35, nodes=512, project=False)
            projected = predict(512)
            print('Fig. 4c mI, nutation, MHz max (drawn / projected / mono), '
                  'corr fixed / projected, quadrature error',
                  sublevel, q, rabi[y.argmax()], rabi[projected.argmax()], np.sqrt(64.-delta**2),
                  np.corrcoef(fixed, y)[0, 1], np.corrcoef(projected, y)[0, 1],
                  max(abs(projected-predict(1024))))
            rows.extend([fixed, projected])
        result[f'fig4c_{sublevel}'] = np.stack(rows)
    x, w = roots_hermitenorm(128)
    w /= np.sqrt(2*np.pi)
    for rabi in [7.5, 8.]:
        dressed = np.hypot(rabi, .35*x)
        mean = dressed @ w
        print('at lock', rabi, 'sigma kHz SI formula vs exact RMS deviation',
              1.e3*.35**2/(2*rabi), 1.e3*np.sqrt((dressed-mean)**2 @ w))
    return result


def lifetimes(s):
    # Fill and outline may repeat the same symbol. Exclude legend markers.
    square = np.array(re.findall(r'([\d.]+) ([\d.]+) (4\.\d+) (4\.\d+) re f', s), float)
    black = np.unique(square[:, :2]+.5*square[:, 2:], axis=0)[1:]
    blue = np.unique(_dots(s), axis=0)[1:]
    triangle = (r'([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) l '
                r'([\d.]+) ([\d.]+) l \1 \2 l f(?!\*)')
    points = np.array(re.findall(triangle, s), float).reshape(-1, 3, 2)
    red = np.unique(points.mean(axis=1), axis=0)
    result = {}
    for name, group, reported in [('T1', black, 3400.), ('bulk', blue, 2200.),
                                  ('shallow', red, 1200.)]:
        t = 10.**((group[:, 0]-61.631)*4./(449.881-61.631))
        p = (group[:, 1]-77.679)/460.
        fit, _ = curve_fit(lambda x, tau: relaxation(x, tau, ceiling=1./3.), t, p, p0=[reported])
        printed = relaxation(t, reported, ceiling=1./3.)
        print('Fig. 5', name, len(t), 'time µs, reported residual RMS', *fit, _rms(p-printed))
        result['fig5_'+name] = np.stack([t, p, printed, relaxation(t, fit, ceiling=1./3.)])
    return result


def _journal(doc, pdf):
    """Check registration of filled circles against the published PRL PDF."""
    from pypdf import PdfReader

    journal = PdfReader(pdf)
    for page, groups in [(3, [(2, 21), (3, 910)]), (4, [(4, 981), (5, 25)])]:
        raw = journal.pages[page-1].get_contents().get_data()
        dots = _dots(' '.join(raw.decode('latin1').split()))
        if len(dots) != sum(n for _, n in groups):
            raise ValueError('expected the original ETH copy of the journal article')
        start = 0
        for child, count in groups:
            original = _dots(_form(doc, page, child))
            published = dots[start:start+count]
            start += count
            scale = np.ptp(published, axis=0)/np.ptp(original, axis=0)
            delta = published-original*scale
            max_error = np.max(abs(delta-np.median(delta, axis=0)))
            print('journal Fig.', child, 'circle paths', count, 'max misalignment pt', max_error)
            if max_error > .005:
                raise ValueError('journal and preprint marker registration differs')


def compare(pdf, journal=None):
    from pypdf import PdfReader

    doc = PdfReader(pdf)
    if journal:
        _journal(doc, journal)
    result = oscillations(_form(doc, 3, 2))
    result.update(spectra(_form(doc, 3, 3)))
    result.update(hyperfine(_form(doc, 4, 4)))
    result.update(lifetimes(_form(doc, 4, 5)))
    return result
