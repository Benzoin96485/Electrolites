"""Reproduce the independent checks in docs/M3_ANISO_CROSS_EFFECT.md."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import constants
from scipy.signal import fftconvolve
from scipy.special import voigt_profile

from benchmarks.aniso_dnp import _check
from electrolites import aniso_dnp as dnp, aniso_hyperfine_epr as hf
from electrolites.aniso_cross_effect import CrossEffect
from electrolites.aniso_endor import MUB_MHZ_T
from electrolites.aniso_nuclear_bath import MU_N_MHZ_T
from electrolites.aniso_radical_pair import Radical

Z = np.array([0., 0., 1.])


def model(e1, e2, n, a, baths, *, temp=77., scale=1.e5, **options):
    # Fix transverse g so the two on-resonance drives are identical.
    site = hf.Nucleus(.5, n/MU_N_MHZ_T, np.outer(Z, [a, 0., 0.]))
    left = Radical(np.array([scale, scale, e1])/MUB_MHZ_T, (site,))
    right = Radical(np.array([scale, scale, e2])/MUB_MHZ_T)
    return CrossEffect(left, right, Z, temp, baths, **options)


def karabanov(slow=False):
    """Fig. 1(c), the same p for both electrons and zero nuclear target."""
    p, d, drive, t1 = (.98, .1, .01, 1.e6) if slow else (.034, .5, .5, 3000.)
    # The dephasing term in the paper is 2/T2 times D[Sz].
    baths = [dnp.Bath(t1, 1/(1/50+.5/t1))]*2+[dnp.Bath(1.e8, 1/(.001+.5e-8))]
    s = model(1.e5, 1.e5+145, -145., .1, baths, temp=1. if slow else 70.,
              coupling_mhz=[-d, -d, 2*d], targets=[-p, -p, 0.])
    return s, p, drive/1.e5


def theory_curves(path):
    """Read Fig. 1(c) colored center lines from the native resolution RGB panel."""
    import pypdf
    _check(path, '8b83a1c86ed0725d3bc7e405568337085e589e14cf2174441f82c98d42c7a52a')
    image = pypdf.PdfReader(str(path)).pages[1]['/Resources']['/XObject']['/Im1']
    rgb = np.frombuffer(image.get_data(), 'u1').reshape(1051, 4886, 3)
    # Blue solid first Rabi drop, dashed blue slow drop. Gold solid
    # and dashed nuclear buildup. Keep regions clear of text and legend.
    x = np.arange(3763, 4857)
    y = np.arange(85, 813)

    def coordinates(pixel, row):
        return 10**(-2+(pixel-3762.5)*10/1094.), (812.54545-row)/729.09091

    blue, gold, red = [np.all(rgb[85:813, 3763:4857] == color, axis=2)
                       for color in ((0, 114, 189), (237, 177, 32), (217, 83, 25))]
    result = {}
    for name, mask, xl, xr, lower, upper in [
            ('fast_e1', blue, 3800, 3960, 130, 730), ('slow_e1', blue, 4260, 4448, 150, 735),
            ('fast_n', gold, 4420, 4610, 150, 725), ('slow_n', gold, 4615, 4800, 150, 725)]:
        pts = []
        for i in range(0, len(y), 6):
            pixels = x[mask[i] & (x >= xl) & (x <= xr)]
            if lower < y[i] < upper and len(pixels):
                # In a few rows the dashed curve enters the right edge
                # of the solid-line window. Use the leftmost stroke.
                strokes = np.split(pixels, np.flatnonzero(np.diff(pixels) > 30)+1)
                pts.append(coordinates(strokes[0].mean(), y[i]))
        result[name] = np.array(pts)
    pts = []
    for i in range(0, len(x), 2):
        pixels = y[red[:, i] & (y >= 105) & (y <= 205)]
        if 4540 < x[i] < 4780 and len(pixels):
            pts.append(coordinates(x[i], pixels.mean()))
    result['slow_e2'] = np.array(pts)
    return result


def compare_theory(path):
    curves = theory_curves(path)
    for label, xy in curves.items():
        s, p, drive = karabanov(label.startswith('slow'))
        time, reference = xy.T
        response = s.buildup(1.e5, drive, time)
        j = label.split('_')[1]
        z = {'n': response.nuclear, 'e1': response.electrons[:, 0], 'e2': response.electrons[:, 1]}[j]
        error = -z/p-reference
        print(label, 'n, RMS, max', len(z), np.mean(error**2)**.5, np.max(abs(error)),
              'time range/us', time.min(), time.max(), 'off', response.off)


def tempol_data(archive):
    """Raw 1H and 13C serial spectra, Q-band derivative trace, CW fit parameters."""
    import re
    from io import StringIO
    _check(archive, '1308c2b7f8924bf686766347f6ff2911c3d4ab1886527afcbb1e7a2e1be4251a')
    signals = []
    with ZipFile(archive) as data:
        for i, count, f0 in ((100, 65, 27800.), (200, 80, 27830.)):
            path = f'4_Data/UW_DNP/{i}/'
            x = f0+10.*np.arange(count)
            headers = [data.read(path+key).decode('latin1') for key in ('acqus', 'acqu2s')]
            td = [int(re.search(r'##\$TD= (\d+)', h)[1]) for h in headers]
            if td != [8652 if i == 100 else 20384, count]:
                raise ValueError('unexpected acquisition length')
            raw = np.frombuffer(data.read(path+'ser'), '<i4').reshape(count, -1)
            a = raw[:, 160:500].astype(float)
            a -= np.mean(a[np.r_[0:4, count-4:count]], axis=0)
            vals, u = np.linalg.eigh(a @ a.T)
            y = u[:, -1]*np.sign(u[20, -1])
            signals.append((x, y/y.max(), vals[-1]/vals.sum()))
        trace = data.read('4_Data/EPR_TEMPOL/50mM_TEMPOL_CW.txt').decode('latin1')
        field, measured = np.loadtxt(StringIO(trace.replace(',', '.')), skiprows=6).T
        fit = data.read('4_Data/EPR_TEMPOL/CW_Fitting.rtf').decode('latin1')
        tensors = np.array(re.findall(r'\d+\.\d+', fit)[-8:], float)
    return signals, field*.1, measured, tensors


def _orientations(tensors, order=48):
    """High-field 14N triplet with equal nuclear sublevel weights."""
    from electrolites.nqr import _directions
    axes, w = _directions(order)
    g = axes*tensors[2:5]
    norm = np.linalg.norm(g, axis=1)
    hfc = np.linalg.norm(g*tensors[5:], axis=1)/norm
    return (np.repeat(norm*MUB_MHZ_T, 3), np.outer(hfc, [-1., 0., 1.]).ravel(),
            np.repeat(w/3, 3))


def _epr(f, centers, w, widths):
    step = f[1]-f[0]
    # Linear deposition on a regular grid followed by Voigt broadening.
    index = (centers-f[0])/step
    lo = np.floor(index).astype(int)
    p = index-lo
    spectrum = np.bincount(lo, weights=w*(1.-p), minlength=len(f))
    spectrum += np.bincount(lo+1, weights=w*p, minlength=len(f))
    spread = voigt_profile((np.arange(len(f))-len(f)//2)*step,
                           widths[0]/np.sqrt(8*np.log(2)), widths[1]/2)
    return fftconvolve(spectrum, spread, mode='same')


def _qband(field, measured, tensors, packet):
    from scipy.optimize import minimize_scalar
    slope, hfc, w = packet
    b = (34184.244-hfc)/slope*1000.
    grid = np.linspace(1191., 1243., 10401)
    for factors in ([1., 1.], [np.sqrt(2*np.log(2)), np.sqrt(3)]):
        widths = tensors[:2]*factors
        derivative = np.gradient(_epr(grid, b, w, widths))

        def error(shift):
            model_y = np.interp(field-shift, grid, derivative)
            x = np.stack([np.ones_like(field), field-field.mean(), model_y], axis=1)
            fit = x @ np.linalg.lstsq(x, measured, rcond=None)[0]
            return np.mean((fit-measured)**2)**.5/np.std(measured)

        fit = minimize_scalar(error, bounds=(-1., 1.), method='bounded')
        print('Q-band FWHM/mT', widths, 'RMS/SD nominal and shifted', error(0.), fit.fun,
              'shift/mT', fit.x)


def ensemble(path, backend, step):
    """Condition independent electron packets on three-spin frequency matching."""
    signals, field, measured, tensors = tempol_data(path)
    packet = _orientations(tensors)
    slope, hfc, w = packet
    print('Q-band points', len(field), 'fit parameters', tensors)
    _qband(field, measured, tensors, packet)
    center = np.mean(tensors[2:5])*MUB_MHZ_T
    v = step*np.arange(-round(650/step), round(650/step)+1)
    widths = tensors[:2]*center/1000.
    envelope = _epr(v, slope+hfc-center, w, widths)
    spacing = (50.*constants.N_A)**(-1/3)*1.e9
    print('ensemble center/MHz, separation/nm', center, spacing)
    for (f, observed, fraction), n, a in zip(signals, (42.58, 10.71), (2., .2), strict=True):
        print('observed', n, len(f), 'weight', fraction, 'extrema', f[observed.argmax()],
              f[observed.argmin()], observed.min())
        baths = [dnp.Bath(309., .81)]*2+[dnp.Bath(4.e5, 100.)]
        pairs = np.interp(v-n/2, v, envelope)*np.interp(v+n/2, v, envelope)
        pairs /= pairs.sum()
        for mode in ('isolated', 'conditioned', 'coupled'):
            distance = [spacing, 0., 0.] if mode == 'coupled' else None
            both = []
            for sign in ((0,) if mode == 'isolated' else (-1, 1)):
                # Half the packets put the nucleus on the lower-frequency
                # electron, half on the higher-frequency electron.
                pair = model(center+sign*n/2, center-sign*n/2, n, a, baths, scale=center,
                             separation_nm=distance)
                scan = pair.steady(center+v, .5/center, backend=backend)
                both.append(scan.nuclear-scan.off[-1])
            weights = envelope/envelope.sum() if mode == 'isolated' else pairs
            shape = fftconvolve(np.mean(both, axis=0), weights, mode='same')
            print(mode, 'static discarded/MHz', pair.discarded_mhz,
                  'extrema separation', v[shape.argmin()]-v[shape.argmax()],
                  'peak spin change', shape.max())
            shape /= shape.max()
            for shift in (0., 28052.5-2.003*MUB_MHZ_T):
                z = np.interp(f-center-shift, v, shape)
                print('shift/MHz', shift, 'extrema', f[z.argmax()], f[z.argmin()],
                      'RMS', np.mean((z-observed)**2)**.5)


def bath_check():
    baths = [dnp.Bath(309., .81)]*2+[dnp.Bath(4.e5, 100.)]
    for d in (0., .001, .01, .1, 1.):
        for choice in ('local', 'eigenstate'):
            pair = model(28000., 28042.58, 42.58, 2., baths,
                         coupling_mhz=[-d, -d, 2*d], relaxation=choice, scale=28000.)
            sig = pair.steady(28000., .5/28000.)
            print('bath', choice, d, 'gap', pair.inner_gap_mhz,
                  'off, on, ratio', sig.off[2], sig.nuclear[0], sig.enhancement[0])


def molecular(backend):
    """Two copies of the computed NH2 doublet. Choose the second orientation by g."""
    from scipy.spatial.transform import Rotation
    from benchmarks.aniso_eseem import amidogen
    from benchmarks.aniso_hyperfine_epr import GN
    from electrolites.kramers import kramers_tensors
    tensors = kramers_tensors(amidogen(), atoms=[1], g_factors={1: GN[1]})
    first = Radical.from_kramers(tensors, {1: .5})
    frame, g, _ = np.linalg.svd(first.g)
    frame *= np.sign(frame[np.argmax(abs(frame), axis=0), np.arange(3)])
    low, high = frame[:, -1], frame[:, 0]
    n = GN[1]*MU_N_MHZ_T
    for tilt in (0., 25.):
        theta = np.deg2rad(tilt)
        field = np.cos(theta)*low+np.sin(theta)*high
        axis = np.cos(theta)*high-np.sin(theta)*low
        zeeman = field @ first.g
        a = (zeeman/np.linalg.norm(zeeman)) @ first.nuclei[0].a_mhz
        corrected = (np.linalg.norm(n*field+a/2)+np.linalg.norm(n*field-a/2))/2
        for target in ([n] if tilt == 0. else [n, corrected]):
            desired = np.linalg.norm(field @ first.g)+target/MUB_MHZ_T
            if desired > g[0]:
                raise ValueError('g range too narrow to match the proton')
            angle = np.arcsin(np.sqrt((desired**2-g[-1]**2)/(g[0]**2-g[-1]**2)))
            rot = Rotation.from_rotvec((theta-angle)*np.cross(low, high)).as_matrix()
            second = Radical(rot @ first.g @ rot.T)
            print('NH2 g, angles/deg', g, tilt, np.rad2deg(angle),
                  'transverse A/MHz', np.linalg.norm(np.cross(a, field)))
            for separation in (None, 2.5*axis):
                s = CrossEffect(first, second, field, 77., [dnp.Bath(309., .81)]*2+[dnp.Bath(4.e5, 100.)],
                                microwave_axis=axis, separation_nm=separation)
                f = s.electron_mhz.mean()+np.linspace(-160., 160., 1281)
                signal = s.steady(f, .00001, backend=backend)
                print('NH2 spacing', separation, 'electron freqs', s.electron_mhz,
                      'difference/nuclear', np.diff(s.electron_mhz)[0], s.nuclear_mhz,
                      'inner gap, discarded MHz', s.inner_gap_mhz, s.discarded_mhz,
                      'nuclear off, min, max', signal.off[2], signal.nuclear.min(), signal.nuclear.max())
                if backend == 'gpu':
                    cpu = s.steady(f, .00001)
                    print('max CPU-GPU nuclear difference', np.max(abs(signal.nuclear-cpu.nuclear)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--theory', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--step', type=float, default=.25)
    parser.add_argument('--molecular', action='store_true')
    args = parser.parse_args()
    bath_check()
    if args.molecular:
        molecular(args.backend)
    if args.theory:
        compare_theory(args.theory)
    if args.archive:
        ensemble(args.archive, args.backend, args.step)


if __name__ == '__main__':
    main()
