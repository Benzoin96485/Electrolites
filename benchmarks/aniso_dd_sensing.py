"""Check switching functions and optical spin signals against published scans."""
import argparse
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso_odmr import RATES, Triplet, hf, Z, MUB_MHZ_T
from electrolites.aniso_odmr import ODMR
from electrolites.aniso_pulsed_odmr import PulsedODMR
from electrolites.aniso_dd_sensing import Magnetometer, Train


def scans(pdf):
    """Reconstruct coordinates from paired vertical shot-noise bounds."""
    from pypdf import PdfReader

    doc = PdfReader(pdf)

    def page(number):
        return ' '.join(doc.pages[number-1].get_contents().get_data().decode('latin1').split())

    def extract(raw, pen, panels, size):
        pattern = (re.escape(pen)+r' w 1 j 0 G ([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) l S')
        x, lo, x2, hi = np.array(re.findall(pattern, raw), float).T
        vertical = x == x2
        limits = np.array([x, .5*(lo+hi), .5*(hi-lo)])[:, vertical]
        return limits.reshape(3, panels, size).transpose(1, 0, 2)

    for w, origin, (x, y, error) in zip([.124, .622, 1.120], [6890.86, 5739.14, 4587.43],
                                        extract(page(3), '8.9176', 3, 46), strict=True):
        gap = np.round(2.+(x-3987.52)/222.638, 3)
        yield Train.cpmg(1, w), gap, (y-origin)/15554.6, error/15554.6
    p4 = page(4)
    for w, (x, y, error) in zip([.124, .374, .622, .872],
                                extract(p4, '8.26736', 4, 51), strict=True):
        # Stacked panels with no numerical y scale, retain the plotting units.
        gap = np.round(.5+(x-1080.82)/492.005, 3)
        yield Train.cpmg(2, w), gap, y, error
    (x, y, error), = extract(p4, '4.37684', 1, 51)
    gap = np.round(2.+(x-3585.29)/2360.525, 3)
    yield Train.xy8(5, .126), gap, (y-6678.69)/34567.5, error/34567.5


def settings(n):
    """Frequency, AC amplitude, starting angle, r, T2 and exponent."""
    return {1: (.5, 2.75e-6, 91.4, .895, 74., .952),
            2: (.5, 2.42e-6, -2.53, .892, 94.7, 1.11),
            40: (.2, 45.6e-9, 181.2, None, None, None)}[n]


def predicted(train, gap):
    n = len(train.axes)
    f, b, phase, r, t2, p = settings(n)
    angle = train.phase(gap, f, b, np.deg2rad(phase), 28030.)
    z = train.ideal(angle)
    return z if t2 is None else z*((1.-r)/(1.+r))*np.exp(-(n*gap/t2)**p)


def nv(pi_us, *, bias=.004, pure=False):
    """Model NV with measured electron slope and trial optical rates."""
    def level(d):
        return Triplet([0., 0., d/hf.MHZ_PER_CM], 28030./MUB_MHZ_T)

    om = ODMR(level(2870.), level(1420.), RATES, bias*Z)
    initial = np.diag([0., 1., 0.]) if pure else None
    study = PulsedODMR(om, 15., (0., .35), initial=initial)
    return Magnetometer(study, 2870.-bias*28030., np.sqrt(2)/(2*pi_us*28030.), pi_us)


def rms(x):
    return np.mean(x**2)**.5


def correlation(x, y):
    return np.corrcoef(x, y)[0, 1]


def compare(pdf, backend):
    out = {}
    offset = None
    for tr, gap, y, dy in scans(pdf):
        n, w = len(tr.axes), tr.width_us
        f, b, phi, *_ = settings(n)
        ideal = predicted(tr, gap)
        short = predicted(Train(tr.axes, 0.), gap)
        # Odd multiples of pi per the captions, each with the printed duration.
        m = nv(w/round(w/.124))
        kwargs = dict(phase_rad=np.deg2rad(phi), backend=backend)
        lab = m.run(tr, gap, f, b, **kwargs)
        blind = m.run(tr, gap, f, b, during_pulses=False, **kwargs)
        refined = m.run(tr, gap, f, b, splits_per_pi=32, steps_per_cycle=64, **kwargs)
        single = nv(w).run(tr, gap, f, b, **kwargs)
        print(n, w, 'correlations zero-width, filtered, lab, single pi',
              *[correlation(y, v) for v in (short, ideal, lab.contrast, single.contrast)])
        print('max lab minus blind and refinement delta', max(abs(lab.contrast-blind.contrast)),
              max(abs(lab.contrast-refined.contrast)))
        if n == 1:
            if offset is None:
                offset = np.mean(y-ideal)
                print('Hahn offset from first scan', offset)
            print('RMS short, finite, finite + first offset',
                  rms(y-short), rms(y-ideal), rms(y-ideal-offset))
        if n == 40:
            x = gap[y.argmax()]
            print('measured peak gap, uncorrected / corrected kHz', x, 500./x, 500./(x+w))
            dense = np.linspace(2.30, 2.45, 15001)
            peak = dense[np.argmax(predicted(tr, dense))]
            print('model peak, uncorrected / corrected kHz', peak, 500./peak, 500./(peak+w))
        out[f'n{n}_{w}'] = np.array([gap, y, dy, ideal, short, lab.photons, lab.opposite,
                                    blind.contrast, refined.contrast, single.contrast])
    return out


def hahn_lines(pdf, *, journal):
    """Digitize the solid curves separately from the measurements in Fig. 2."""
    from pypdf import PdfReader

    p = PdfReader(pdf).pages[3 if journal else 2]
    s = ' '.join(p.get_contents().get_data().decode('latin1').split())
    if journal:
        prefix = r'2 J q 1 0 0 1 (95\.089) ([\d.]+) cm 0 0 m '
        origin, scale, baseline, sy = 136.259, 20.7912, [693.996, 586.442, 478.888], 1452.58
    else:
        prefix = r'8\.9176 w 2 J 1 j 0 G ([\d.]+) ([\d.]+) m '
        origin, scale, baseline, sy = 3987.52, 222.638, [6890.86, 5739.14, 4587.43], 15554.6
    paths = re.findall(prefix+r'((?:[-\d.]+ [-\d.]+ l ){100,})S', s)
    for (x0, y0, raw), zero, width in zip(paths, baseline, [.124, .622, 1.120], strict=True):
        xy = np.array(re.findall(r'([-\d.]+) ([-\d.]+) l', raw), float)
        start = np.array([x0, y0], float)
        if journal:
            xy += start
        x, y = np.vstack([start, xy]).T
        yield Train.cpmg(1, width), 2.+(x-origin)/scale, (y-zero)/sy


def check_lines(pdf, journal):
    result = []
    offset = None
    for tr, gap, y in hahn_lines(pdf, journal=journal):
        f, b, phi, r, _, _ = settings(1)
        published = predicted(tr, gap)
        constant = (1.-r)/(1.+r)*np.sin(tr.phase(gap, f, b, np.deg2rad(phi), 28030.))
        if offset is None:
            offset = np.mean(y-constant)
            print('solid line offset from 124 ns, constant amplitude', offset)
        print('journal' if journal else 'preprint', tr.width_us, len(gap),
              'solid line RMS Eq A1, Eq A1 + offset, constant + offset',
              rms(y-published), rms(y-published-offset), rms(y-constant-offset))
        result.append(np.array([np.full_like(gap, tr.width_us), gap, y, published, constant+offset]))
    return np.hstack(result)


def harmonics(backend, *, splits=32):
    """Weak XY anomalous rotations, starting on +x, measured before analysis."""
    pi = .25
    m = nv(pi, bias=.025, pure=True)
    theta, freq = .001, .125
    result = []
    for axes in ['Y'*16, 'XYXY'*4, 'XYXYYXYX'*2]:
        tr = Train(axes, pi)
        for harmonic in [2., 4., 8.]:
            dt = .5/freq/harmonic
            phases = np.arange(4)*np.pi*.5-np.pi/(2.*harmonic)
            values = []
            for active in (False, True):
                out = m.run(tr, dt-pi, freq, theta*.5/(pi*28030.), phases, preparation='Y',
                            during_pulses=active, backend=backend, splits_per_pi=splits)
                z = (out.before_readout[:, 1, 1]-out.before_readout[:, 2, 2]).real
                rate = (z[:2]-z[2:])/(2*len(axes)*theta)
                values.append(np.linalg.norm(rate))
            print(axes, harmonic, 'blind, active', *values)
            result.append(values)
    return np.array(result)


def signed_resonances(backend):
    tr = Train.cpmg(2, .124)
    gap = (2*np.arange(4)+1)/1.-tr.width_us
    phase = tr.phase(gap, .5, 1.e-6, 0., 28030.)
    m = nv(.124)
    y = m.run(tr, gap, .5, 1.e-6, backend=backend)
    z = m.run(tr, gap, .5, 1.e-6, np.pi, backend=backend)
    odd = .5*(y.contrast-z.contrast)
    print('alternate CP phases, optical odd response', phase, odd)
    return np.array([gap, phase, odd])


def molecular(backend):
    from benchmarks.aniso_odmr import nh_tensors, resonances, triplet

    ref, calc = nh_tensors()
    carrier = resonances(ref, .005)[1]
    es = triplet(1420., nuclei=(hf.Nucleus(1., .403761, 0.),))
    freq = np.linspace(.3, .7, 41)
    curves = []
    for gs in (ref, calc):
        om = ODMR(gs, es, RATES, .005*Z, nuclear_reset_per_us=.05)
        s = PulsedODMR(om, 20., [0., .3])
        m = Magnetometer(s, carrier, np.sqrt(2.)*5./28030., .1)
        out = m.run(Train.xy8(1, .1), .9, freq, .25e-6, backend=backend, steps_per_cycle=64)
        print('NH carrier MHz, omitted ratio, contrast range', carrier, max(out.omitted_ratio),
              np.ptp(out.contrast))
        curves.append(out.contrast)
    print('NH max contrast delta', max(abs(curves[0]-curves[1])))
    return np.array([freq, *curves])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--preprint', type=Path)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = dict(harmonics=harmonics(args.backend), signed=signed_resonances(args.backend))
    if args.preprint:
        result.update(compare(args.preprint, args.backend))
        result['preprint'] = check_lines(args.preprint, False)
    if args.journal:
        result['journal'] = check_lines(args.journal, True)
    if args.nh:
        result['nh'] = molecular(args.backend)
    if args.output:
        np.savez(args.output, **result)


if __name__ == '__main__':
    main()
