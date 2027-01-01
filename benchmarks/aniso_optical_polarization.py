"""Check nuclear polarization against field- and angle-dependent measurements."""
import argparse
from pathlib import Path
import re

import numpy as np
from scipy.optimize import least_squares

from benchmarks.aniso_odmr import X, Z, MU_N_MHZ_T, MUB_MHZ_T, hf, Rates, Triplet
from electrolites.aniso_optical_polarization import Polarizer, Relaxation


def field(gauss, degrees):
    x, z = np.broadcast_arrays(gauss, np.deg2rad(degrees))
    return x[..., None]*1.e-4*(np.cos(z)[..., None]*Z+np.sin(z)[..., None]*X)


def _triplet(d, electron, spin, nuclear, a, q=None, strain=0.):
    nucleus = hf.Nucleus(spin, nuclear/MU_N_MHZ_T, a, q)
    tensor = np.array([[0., 0., strain], [0., 0., 0.], [strain, 0., d]])
    return Triplet(tensor/hf.MHZ_PER_CM, electron/MUB_MHZ_T, (nucleus,))


def nitrogen14(*, strain=0., transfer='populations', isc=57., back=1.):
    """Busaite et al. Table I and Eqs. 1-5, with two explicit rate scales."""
    q = [0., 0., -4.96]
    ground = _triplet(2870., 28025., 1., 3.077, [-2.70, -2.70, -2.16], q, strain)
    excited = _triplet(1420., 28025., 1., 3.077, [-23., -23., -40.], q)
    times = Relaxation.from_times
    return Polarizer(ground, excited, Rates(66., isc/20., isc, back, back),
                     electron=(times(1.e4, 100.), times(1.e3, .01)),
                     nuclear=(times(1.e7, 10.), times(1.e5, 1.e3)), transfer=transfer)


def nitrogen15(*, historical=False, transfer='coherent', rates=Rates(63.2, 10.8, 60.7, .8, .4)):
    """Jacques et al. signed D convention or the later Bürgler et al. tensors."""
    if historical:
        gs = _triplet(2870., 28025., .5, 0., -3.05)
        es = _triplet(-1420., 28025., .5, 0., 60.)
    else:
        gs = _triplet(2870.760402, 28024.94716, .5, -4.31744, [3.65, 3.65, 3.03])
        es = _triplet(1420., 28024.94716, .5, -4.31744, [-39.2, -39.2, -57.8])
    return Polarizer(gs, es, rates, transfer=transfer)


def jacques(gauss, ratio=.009):
    """Two-state, rapid precession limit in arXiv 0808.0154 Eqs. 2-6."""
    def flip(b):
        return 60.**2/((2.8025*b-1420.-30.)**2+2*60.**2)

    plus, minus = flip(gauss), flip(-gauss)
    return (plus-minus)/(plus+minus+2*ratio)


def _form(reader, page, names):
    obj = reader.pages[page]
    for name in names:
        obj = obj['/Resources']['/XObject']['/Im'+name]
    return ' '.join(obj.get_data().decode('latin1').split())


def _symbols(raw, marker):
    moves = re.findall(r'1 0 0 1 ([\d.\-]+) ([\d.\-]+) cm /M'+str(marker)+r' Do', raw)
    return np.cumsum(np.array(moves, float), axis=0).T


def busaite(pdf):
    """Read the plotted markers from Figs. 3(c) and 4(b) of arXiv 2009.10516."""
    from pypdf import PdfReader

    reader = PdfReader(pdf)
    fig = _form(reader, 5, '31')
    x, y = _symbols(fig, 0)
    if len(x) != 1094:
        raise ValueError('unexpected data count in Fig. 3')
    b = (x-81.)*1400./502.2
    p = (y-62.866734)/304.890005
    curves = fig.split('502.2 332.64 re W n ')[1:5]
    # Interpolation of the separately plotted theoretical curve for 0.2 degrees.
    line = np.array(re.findall(r'([\d.]+) ([\d.]+) [ml] ', curves[1]), float)
    theory = np.interp(b, (line[:, 0]-81.)*1400./502.2, (line[:, 1]-62.866734)/304.890005)
    yield .2, b, p, theory
    fig = _form(reader, 6, '41')
    # Orange circles, green diamonds, red triangles and purple squares in
    # the legend. M0-5 and M9-10 are caps of vertical error bars.
    for marker, angle in [(11, .11), (6, .21), (7, .33), (8, .46)]:
        x, y = _symbols(fig, marker)
        visible = (x >= 81.) & (x <= 583.2)
        yield angle, (x[visible]-81.)*300./502.2+800., (y[visible]-63.51901)/330.034585, None


def jacques_points(pdf):
    """Centers of the circular symbols from both panels of Fig. 3."""
    from pypdf import PdfReader

    raw = _form(PdfReader(pdf), 2, '3')
    # At the first Bezier endpoint x equals the center, y is from the start.
    path = r'[\d.]+ ([\d.]+) m [\d.]+ [\d.]+ [\d.]+ [\d.]+ ([\d.]+) [\d.]+ c '
    y, x = np.array(re.findall(path, raw), float).T
    if len(x) != 45:
        raise ValueError('unexpected symbol count in Fig. 3')
    for mask, x0, dx, y0, dy, scale in [
            (x < 200., -7.049989, .566234, 225.2633, .4900662, 1000./278.),
            (x > 200., 193.8, .559586, 226.28, .4911704, 2./243.)]:
        yield ((x[mask]-x0)/dx-63.)*scale, (396.-(y0-y[mask])/dy)/376.


def rms(x):
    return np.mean(np.square(x))**.5


def compare14(pdf, backend):
    results = {}
    for angle, b, measured, theory in busaite(pdf):
        data = [b, measured]
        if theory is not None:
            print('Fig 3 published line RMS', rms(theory-measured))
            data.append(theory)
        for transfer in ['populations', 'resolved']:
            out = nitrogen14(transfer=transfer).steady(field(b, angle), 5., backend=backend)
            pred = out.ground_zero.polarization
            data.append(pred)
            near = np.argmin(abs(b-1024.))
            print('14N', angle, transfer, len(b), 'rms', rms(pred-measured),
                  'near GSLAC', b[near], measured[near], pred[near])
            if theory is not None:
                print('RMS vs theory', rms(pred-theory), 'vs data away from dips',
                      rms((pred-measured)[np.min(abs(b[:, None]-[200., 512., 590.]), axis=1) > 10.]))
        results['field14_'+str(angle)] = np.array(data)
    return results


def compare15(pdf, backend):
    (b, y), (a, z) = jacques_points(pdf)
    ratio = least_squares(lambda x: jacques(b, x[0])-y, [.009], bounds=(0., 1.)).x[0]
    print('Jacques Eq. 6 RMS, fit ratio, fit RMS', rms(jacques(b)-y), ratio, rms(jacques(b, ratio)-y))
    fields = np.concatenate([field(b, 0.), field(472., a)])
    rows = []
    for historical in [True, False]:
        model = nitrogen15(historical=historical)
        out = model.steady(fields, 5., backend=backend)
        sign = -1. if historical else 1.
        p = sign*out.ground_zero.polarization
        print('15N historical', historical, 'field and angle RMS', rms(p[:len(b)]-y),
              rms(p[len(b):]-z), 'signed conditional', out.ground_zero.polarization[len(b)])
        rows.append(p)
    return dict(field15=np.array([b, y, jacques(b), *[r[:len(b)] for r in rows]]),
                angle15=np.array([a, z, *[r[len(b):] for r in rows]]))


def jacques_line(pdf):
    """Recover Fig. 3(a)'s red curve independently from its filled PDF paths."""
    from pypdf import PdfReader

    raw = _form(PdfReader(pdf), 2, '3').rsplit(' c f* 1 0 0 sc ', 1)[1]
    polygons = re.findall(r'([\d. ]+m (?:[\d. ]+l )+)f ', raw)
    vertices = np.array([re.findall(r'[\d.]+', item) for item in polygons], float)
    if vertices.shape != (269, 12):
        raise ValueError('unexpected red curve paths')
    x, y = vertices.reshape(-1, 6, 2).mean(axis=1).T
    lines = re.findall(r'cm ([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) l S Q', raw)
    if len(lines) != 28:
        raise ValueError('unexpected red curve segments')
    u, v = np.array(lines, float).reshape(-1, 2, 2).mean(axis=1).T
    b = (np.r_[(x+7.049989)/.566234, u]-63.)*1000./278.
    p = (396.-np.r_[(225.2633-y)/.4900662, v])/376.
    return b, p


def check_line(pdf):
    b, p = jacques_line(pdf)
    residual = jacques(b)-p
    print('red line samples, Eq. 6 RMS', len(p), rms(residual))
    # Conservative rounding control allowing one plot unit in both axes,
    # either sign for A/2 in the center and the caption interval for the rate.
    # For each B, P increases with p+ and decreases with p- and ratio.
    xlo = (b-1000./278.)*2.8
    xhi = (b+1000./278.)*2.803
    distances = np.maximum(0., np.maximum(1390.-xhi, xlo-1450.))
    a = 60.**2/(distances**2+2*60.**2)
    m = 60.**2/((1450.+xhi)**2+2*60.**2)
    upper = (a-m)/(a+m+2*.008)
    excess = np.maximum(0., p-1./376.-upper)
    print('samples above generous upper bound', sum(excess > 0.), 'max excess', max(excess))

    def model(c, w, r):
        plus = .5/(1.+((b-c)/w)**2)
        minus = .5/(1.+((b+c)/w)**2)
        return (plus-minus)/(plus+minus+2*r)

    fixed = least_squares(lambda x: jacques(b, x[0])-p, [.009], bounds=(0., 1.))
    effective = least_squares(lambda x: model(*x)-p, [500., 30., .009], bounds=(0., np.inf))
    print('red line fit only rate, RMS', fixed.x, rms(fixed.fun))
    print('effective center, HWHM, ratio, RMS', effective.x, rms(effective.fun))
    print('diagnostic center reversal and rate /4, RMS',
          rms(model(1390./2.8025, np.sqrt(2)*60./2.8025, .009/4.)-p))
    return np.array([b, p, jacques(b), upper, model(*effective.x)])


def molecular(backend):
    from benchmarks.aniso_odmr import nh_tensors, RATES

    ref, calc = nh_tensors()
    es = _triplet(1420., 28025., 1., .403761*MU_N_MHZ_T, 0.)
    # Fixed optical test cycle, only ground tensors vary.
    b = np.linspace(2.30, 2.37, 71)
    curves = []
    for gs in (ref, calc):
        medium = Relaxation(reset=.001)
        m = Polarizer(gs, es, RATES, nuclear=(medium, medium))
        out = m.steady(b[:, None]*Z, 5., backend=backend)
        p = out.ground_zero.polarization
        curves.append(p)
        print('NH at largest absolute conditional P', b[abs(p).argmax()], p[abs(p).argmax()])
    print('NH max delta', max(abs(curves[0]-curves[1])))
    return np.array([b, *curves])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--busaite', type=Path)
    parser.add_argument('--jacques', type=Path)
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = {}
    b = np.array([20., 450., 512., 1024.])
    for angle in [0., .11, .2, .21, 1.]:
        s = nitrogen14().steady(field(b, angle), 5., backend=args.backend)
        print('14N', angle, 'conditional', s.ground_zero.polarization, 'all', s.ensemble.polarization)
    if args.nh:
        results['nh'] = molecular(args.backend)
    if args.jacques:
        results['red'] = check_line(args.jacques)
        results.update(compare15(args.jacques, args.backend))
    if args.busaite:
        results.update(compare14(args.busaite, args.backend))
    if args.output:
        np.savez(args.output, **results)


if __name__ == '__main__':
    main()
