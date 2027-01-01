"""Sequential readout of an AC field, from microwave and optical gates to FFT."""
import argparse
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso_dd_sensing import nv
from electrolites.aniso_dd_sensing import Train
from electrolites.aniso_sequential_readout import SequentialReadout, spectrum


TRAIN = Train('XYXY'*4, .080)
SLOPE = 28030.
RMS = .3211e-6


def experiment():
    # 5.4 mT in the supplement. The reserved optical time is a trial budget.
    return SequentialReadout(nv(.080, bias=.0054), TRAIN, .420, 50., overhead_us=40.)


def calibration():
    area = TRAIN.response(.42, 1.).real.item()
    normalized = area*np.pi/(2.*8.)
    bpi = .5/(SLOPE*area)
    print('normalized weighting, Bpi peak in uT', normalized, 1.e6*bpi)
    print('Vpp for pi, linear extrapolation from 34 mVpp', .034*bpi/(np.sqrt(2.)*RMS))
    return bpi


def voltages(supplement):
    """Rough first-trough bounds from the embedded raster in Fig. S4(a)."""
    from pypdf import PdfReader

    page = PdfReader(supplement).pages[3]
    rgb = np.asarray(page.images[1].image, dtype=int)
    if rgb.shape != (902, 1383, 3):
        raise ValueError('unexpected Fig. S4 dimensions')
    red, green, blue = rgb.transpose(2, 0, 1)
    gray = (red > 60) & (red < 122) & (red == green) & (red == blue)
    colors = [gray, (red > green+70) & (red > blue+70),
              (blue > green+50) & (blue > red+90), (green > red+60) & (green > blue+15)]
    y, x = np.indices(red.shape)
    frame = ((x >= 188) & (x < 619) & (y > 95) & (y < 714)
             & ~((x > 291) & (x < 526) & (y < 193)))
    first = []
    for k, color in enumerate(colors, start=1):
        mask = frame & color
        trough = mask & (y >= y[mask].max()-6)
        span = (np.array([x[trough].min(), x[trough].max()])-176.)/111.75
        first.append(span)
        print('XY4', k, 'first Vpp span, scaled to 16 pulses', span, span*k/4.)
    return np.array(first)


def digitize(pdf, journal=False):
    """Recover the two polylines and the independent 5 ms zoom in Fig. 3."""
    from pypdf import PdfReader

    p, key = (5, '/Im8') if journal else (2, '/Im3')
    raw = PdfReader(pdf).pages[p]['/Resources']['/XObject'][key].get_data()
    s = ' '.join(raw.decode('latin1').split())
    paths = re.findall(r'([-\d.]+) ([-\d.]+) m ((?:[-\d.]+ [-\d.]+ l ){10,})', s)
    rows = [np.array([(x, y)]+re.findall(r'([-\d.]+) ([-\d.]+) l', line), float)
            for x, y, line in paths]

    def join(parts):
        if any(not np.array_equal(a[-1], b[0]) for a, b in zip(parts[:-1], parts[1:])):
            raise ValueError('broken PDF path')
        return np.concatenate([parts[0]]+[p[1:] for p in parts[1:]]).T

    # The path vertices are quantized graph coordinates, not raw samples.
    if len(rows) != 73:
        raise ValueError('expected the original Fig. 3 vector graphic')
    x, y = join(rows[:44])
    f = 4000.+(x-829.04)*6000./(1570.98-829.04)
    a = 10.**((186.98-y)*5./(800.03-186.98))
    tx, ty = join(rows[44:])
    signal = (1361.-ty)*.014/650.
    circles = re.findall(r'([\d.]+) ([\d.]+) m (?:[\d.]+ ){6}c', s)
    cx, cy = np.array(circles, float).T
    zoom = np.stack([(cx+10.5-360.)*.005/1260.+.045, (2366.-cy)*.012/650.])
    return np.stack([f, a]), np.stack([(tx-396.)/1188., signal]), zoom


def measured(data):
    (f, a), (time, y), (tz, zz) = data
    print('vertices in Fig. 3(a,b,c)', len(f), len(y), len(zz))
    print('zoom start s, RMS against b', tz[0], np.mean((zz-y[898:1000])**2)**.5)
    maxima = [a[abs(f-peak) < 20.].max() for peak in (4000., 8000.)]
    print('plotted peak ratio', maxima[1]/maxima[0])
    # Identify the three abrupt slips by the large five-shot differences.
    jumps = np.flatnonzero(abs(y[5:]-y[:-5]) > .00258)
    groups = np.split(jumps, np.flatnonzero(np.diff(jumps) > 5)+1)
    slips = np.array([group[0]+5 for group in groups])
    print('inferred slips before vertices', slips)
    if not np.array_equal(slips, [7003, 10557, 14991]):
        raise ValueError('check Fig. 3(b) sampling')
    index = np.arange(len(y))
    t = index+np.searchsorted(slips, index, side='right')
    print('assigned last index, max time error µs', t[-1], max(abs((t+1)*50.-time*1.e6)))
    phase = 2*np.pi*(t % 5)/5
    design = np.stack([np.ones_like(y), np.cos(phase), np.sin(phase),
                       np.cos(2*phase), np.sin(2*phase)], axis=1)
    fit = np.linalg.lstsq(design, y, rcond=None)[0]
    peak = np.hypot(fit[1::2], fit[2::2])
    print('peak amplitudes, 8/4 ratio', *peak, peak[1]/peak[0])
    blocks = []
    for left in range(0, 20000, 2000):
        use = (t >= left) & (t < left+2000)
        c = np.linalg.lstsq(design[use], y[use], rcond=None)[0]
        blocks.append(np.hypot(c[1::2], c[2::2]))
    blocks = np.array(blocks)
    relative = blocks[:, 1]/blocks[:, 0]
    print('first uninterrupted block ratio, ten-block range',
          relative[0], relative.min(), relative.max())
    # Evaluate a Fourier sum only over observed residuals. Zeros at
    # unevaluated positions implement that mask, with no imputed data.
    residual = np.zeros(20000)
    residual[t] = y-design @ fit
    ratio = abs(np.fft.rfft(residual))*2/len(y)/peak[0]
    for lo, hi in [(2000, 3000), (5000, 7000)]:
        band = a[(f >= lo) & (f < hi)]
        print('pT at 1 s', lo, hi, 'a RMS, a mean, b residual RMS',
              RMS*1.e12*np.mean(band**2)**.5, RMS*1.e12*band.mean(),
              RMS*1.e12*np.mean(ratio[lo:hi]**2)**.5)
    print('red line calibrated pT', RMS*1.e12*10.**((185.03-564.01)*5./613.05))
    return dict(fft=np.stack([f, a]), trace=np.stack([time, t, y]), zoom=np.stack([tz, zz]),
                coefficients=fit, block_peaks=blocks, residual_ratio=ratio)


def compare(backend, rms):
    seq = experiment()
    peak = np.sqrt(2.)*rms
    f = .996
    print('B peak µT, phase modulation rad', peak*1.e6,
          2*np.pi*SLOPE*peak*abs(TRAIN.response(.42, f)[0]))
    ideal = seq.ideal(f, peak, 20000, SLOPE)
    lab = seq.run(f, peak, 20000, backend=backend)
    finer = seq.run(f, peak, 5, backend=backend, splits_per_pi=32, steps_per_cycle=64)
    print('alias Hz, largest refinement delta', lab.alias_hz,
          max(abs(finer.photons-lab.photons[:5])))
    for series in (ideal, lab.photons):
        a = spectrum(series, 50.).amplitude
        print('DC, 4 and 8 kHz RMS, ratio', a[0], a[4000], a[8000], a[8000]/a[4000])
    # Scan the unknown starting phase over one full cycle in 1-degree steps.
    phase = np.arange(360)*np.pi/180.
    raw = seq.sensor.run(TRAIN, .42, f, peak, phase, backend=backend).photons
    cycle = raw[(np.arange(360)[:, None]-72*np.arange(5)) % 360]
    amp = abs(np.fft.rfft(cycle, axis=1))
    ratio = amp[:, 2]/amp[:, 1]
    print('lab 8/4 range vs initial phase', min(ratio), max(ratio))
    return dict(ideal=ideal, photons=lab.photons, phase_scan=raw, refinement=finer.photons)


def molecular(backend):
    from benchmarks.aniso_odmr import nh_tensors, resonances, RATES, triplet, hf, Z
    from electrolites.aniso_odmr import ODMR
    from electrolites.aniso_pulsed_odmr import PulsedODMR
    from electrolites.aniso_dd_sensing import Magnetometer

    ref, calc = nh_tensors()
    carrier = resonances(ref, .005)[1]
    es = triplet(1420., nuclei=(hf.Nucleus(1., .403761, 0.),))
    records = []
    for gs in (ref, calc):
        om = ODMR(gs, es, RATES, .005*Z, nuclear_reset_per_us=.05)
        study = PulsedODMR(om, 20., (0., .3))
        sensor = Magnetometer(study, carrier, np.sqrt(2.)*5./28030., .1)
        seq = SequentialReadout(sensor, Train.xy8(1, .1), .9, 50., overhead_us=40.)
        out = seq.run(.496, .25e-6, 20000, backend=backend, steps_per_cycle=64)
        a = out.spectrum().amplitude
        print('NH carrier MHz, omitted ratio, DC / 4 / 8 kHz photons',
              carrier, out.omitted_ratio, a[0], a[4000], a[8000])
        records.append(out.photons)
    print('NH max photon delta', max(abs(records[0]-records[1])))
    return np.array(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--preprint', type=Path)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    bpi = calibration()
    result = compare(args.backend, RMS)
    if args.journal:
        data = digitize(args.journal, journal=True)
        if args.preprint:
            for x, y in zip(data, digitize(args.preprint), strict=True):
                np.testing.assert_array_equal(x, y)
        result.update(measured(data))
    elif args.preprint:
        result.update(measured(digitize(args.preprint)))
    if args.supplement:
        spans = voltages(args.supplement)
        result['vpp'] = spans
        scaled = spans*np.arange(1, 5)[:, None]/4.
        print('common scaled interval Vpp', scaled[:, 0].max(), scaled[:, 1].min())
        field = .034*bpi/(np.sqrt(2.)*spans[-1])
        print('diagnostic RMS uT at 34 mVpp', field*1.e6)
        diagnostic = compare(args.backend, .034*bpi/(np.sqrt(2.)*spans[-1].mean()))
        result.update({'s4_'+k: v for k, v in diagnostic.items()})
    if args.nh:
        result['nh'] = molecular(args.backend)
    if args.output:
        np.savez(args.output, **result)


if __name__ == '__main__':
    main()
