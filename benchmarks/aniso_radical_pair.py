"""Spin chemistry controls. See docs/M3_ANISO_RADICAL_PAIR.md."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso_eseem import ISOTOPES, amidogen
from electrolites import aniso_hyperfine_epr as hf, aniso_radical_pair as rp
from electrolites.kramers import kramers_tensors

# Fay et al., arXiv:1710.11106, Tables I, II. Magnitudes from experiment,
# signs from DFT. Isotropic couplings in magnetic field units, mT.
PTZ = [-.113, -.113, -.050, -.050, -.249, -.249, .050, .050, .634]
PDI = [.0785, .0785, -.1720, -.1720, .0575, .0575, -.0621, -.0621]
# Tables III and V, Eq. (15). 2J / |gamma_e| in mT, rates in 1/us,
# empirical background x in absolute triplet yield, reported lifetime ns.
WIRES = {2: (170., 47.4, 27500., .0416, 21.),
         3: (31., 2.16, 3800., .525, 330.),
         4: (6.4, 2.45, 350., 0., 217.),
         5: (1.5, 2.89, 60., 0., 121.)}


def _pdf(path):
    import pypdf
    digest = '7bea9784fe89163906745be97a6abe95fde033d5e8c187ba4ac14a7068c3d75c'
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('calibrated for the documented arXiv PDF only')
    return pypdf.PdfReader(str(path))


def observations(path):
    """Read only the black cross markers in Figs. 5 and 6."""
    pdf = _pdf(path)
    line = rb'([.\d]+) ([.\d]+) m\n([.\d]+) ([.\d]+) l\nS\n'
    for page in (6, 7):
        form = pdf.pages[page-1]['/Resources']['/XObject'][f'/Im{page-1}'].get_data()
        marks = re.findall(rb'^'+line+line, form, flags=re.M)
        for panel in range(2):
            n = 2*(page-5)+panel
            y0 = (4580, 1580)[panel]
            xy = []
            for row in marks:
                a, b, c, d, x, y, xx, yy = map(float, row)
                if (b == d and xx == x and abs(c-a-72) < .05 and abs(yy-y-72) < .05
                        and (b > 2780) == (panel == 0)):
                    # The lower panel of Fig. 6 has a final legend symbol.
                    if n == 5 and abs(x-2084.6) < .01:
                        continue
                    xy.append((x, b))
            x, y = np.asarray(xy).T
            if len(x) != {2: 39, 3: 25, 4: 61, 5: 21}[n] or min(np.diff(x)) <= 0.:
                raise ValueError('unexpected marker positions')
            yield n, (x-680)*{2: 600., 3: 120., 4: 12., 5: 6.}[n]/3000, 1+(y-y0)/2400


def curves(path):
    """Final theoretical polylines of Fig. 6. Keep separate from observations."""
    form = _pdf(path).pages[6]['/Resources']['/XObject']['/Im6'].get_data()
    for n, color, origin, scale in [(4, b'0 0 1', 4580, 12.), (5, b'1 0 0', 1580, 6.)]:
        start = color+b' RG\n680 '+str(origin).encode()+b' m\n'
        line = form.split(start, 1)[1].split(b'\nS\n', 1)[0]
        points = re.findall(rb'([.\d]+) ([.\d]+) l', line)
        x, y = np.array([(680, origin), *points], float).T
        # Last point in each polyline is clipped against the frame.
        yield n, (x[:-1]-680)*scale/3000, 1+(y[:-1]-origin)/2400


def radicals(delta_g=False):
    geo = 2.0023
    mhz_per_mt = geo*rp.MUB_MHZ_T*.001

    def radical(couplings, hydrogens, g):
        nuclei = [hf.Nucleus(.5 if i < hydrogens else 1., 0., a*mhz_per_mt)
                  for i, a in enumerate(couplings)]
        return rp.Radical(g, tuple(nuclei))

    a = radical(PTZ, 8, 2.0053 if delta_g else geo)
    b = radical(PDI, 6, 2.0028 if delta_g else geo)
    return a, b, mhz_per_mt


def wire(n, field_mt, *, samples, seed, adjusted=False, delta_g=False, hybrid=False):
    a, b, mhz_per_mt = radicals(delta_g)
    exchange, ks, kt, x, _ = WIRES[n]
    if adjusted and n == 5:
        exchange = 1.75
    pair = rp.Pair(a, b, coupling_mhz=exchange*mhz_per_mt, frozen_samples=samples, seed=seed,
                   quantum_sites=[(0, 8)] if hybrid else [])
    out = [pair.evaluate([0., 0., m*.001], ks_per_us=ks, kt_per_us=kt,
                         times_us=[] if n < 4 else [.050, .055]) for m in field_mt]
    if n < 4:
        data = np.array([r.triplet_yield for r in out])
        traces = np.vstack((data, data+x))
    else:
        traces = np.stack([r.survival for r in out]).T
    return traces/traces[:, :1], out[0].mean_lifetime_us*1000


def compare(path, samples, seed, hybrid):
    for n, field, measured in observations(path):
        print('n', n, 'measurements', len(field), 'extremum mT',
              field[np.argmax(measured) if n < 4 else np.argmin(measured)])
        for alternative in ([False, True] if n in (2, 5) else [False]):
            options = dict(hybrid=hybrid, adjusted=alternative and n == 5, delta_g=alternative and n == 2)
            y, lifetime = wire(n, field, samples=samples, seed=seed, **options)
            print(options, 'mean lifetime at B=0 ns', lifetime,
                  'RMSE', np.sqrt(np.mean((y-measured)**2, axis=1)),
                  'extrema', field[np.argmax(y, axis=1) if n < 4 else np.argmin(y, axis=1)],
                  'last field', y[:, -1])


def quantum(path, backend, samples, seed, tolerance, published, scan):
    left, right, factor = radicals()
    times = np.arange(48, 59)*.001 if scan else [.050, .055]
    print('delays us', times)
    for n, fields, y in (curves if published else observations)(path):
        if n < 4:
            continue
        exchange, ks, kt, _, _ = WIRES[n]
        splits = [exchange] if n == 4 else ([1.75] if published else [exchange, 1.75])
        print('Comparing to', 'Fig 6 final simulation' if published else 'experiment', len(fields))
        for split in splits:
            pair = rp.QuantumTrace(left, right, coupling_mhz=split*factor, ks_per_us=ks,
                                   kt_per_us=kt, backend=backend)
            print('Quantum n', n, 'dimension', pair.dimension, 'samples', samples, 'split', split)
            populations = []
            for j, b in enumerate(fields):
                trace = pair.propagate(b*.001, times, samples=samples,
                                       seed=seed, tolerance=tolerance)
                populations.append(trace.survival)
                if j % 10 == 0:
                    print('B/mT', b, 'matvecs', trace.matvecs_per_sample,
                          'survival', trace.survival.mean(axis=0))
            populations = np.stack(populations)
            ratios = populations/populations[0]
            signal = populations.mean(axis=1)
            signal /= signal[0].copy()
            print('Quantum n', n, 'split', split,
                  'RMSE', np.sqrt(np.mean((signal-y[:, None])**2, axis=0)),
                  'extrema', fields[np.argmin(signal, axis=0)], 'last', signal[-1])
            if samples > 1:
                print('max sample std of ratios', np.std(ratios, axis=1, ddof=1).max(axis=0))
            del pair


def molecular():
    soc = amidogen()
    gn = {i: site.g_n for i, site in ISOTOPES.items()}
    tensors = kramers_tensors(soc, atoms=list(gn), g_factors=gn)
    a = rp.Radical.from_kramers(tensors, {i: site.spin for i, site in ISOTOPES.items()})
    print('NH2 projected spin singular values', a.spin_weights)
    b = rp.Radical()
    pair = rp.Pair(a, b, coupling_mhz=32., separation_nm=[.2, .3, 1.7])
    static = rp.Pair(a, b, coupling_mhz=32., separation_nm=[.2, .3, 1.7],
                     frozen_samples=4096, seed=87)
    for field_mt in (0., .25, 2., 10., 80.):
        results = [m.evaluate([0., 0., field_mt*.001], ks_per_us=5., kt_per_us=1.2)
                   for m in (pair, static)]
        print('NH2 and bare spin', field_mt, 'mT triplet quantum, frozen',
              [float(r.triplet_yield) for r in results])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wires', type=Path, help='Fay et al. author manuscript PDF')
    parser.add_argument('--samples', type=int, help='default 4096 frozen or 2 quantum')
    parser.add_argument('--seed', type=int, default=93)
    parser.add_argument('--hybrid', action='store_true', help='retain the PTZ nitrogen as a quantum spin')
    parser.add_argument('--quantum', choices=['cpu', 'gpu'], help='full nuclear trace on wires 4,5')
    parser.add_argument('--scan', action='store_true', help='sensitivity to 48-58 ns delays')
    parser.add_argument('--published', action='store_true', help='compare to final theoretical curves')
    parser.add_argument('--tolerance', type=float, default=1.e-11)
    args = parser.parse_args()
    if args.quantum:
        if not args.wires:
            parser.error('--quantum requires --wires')
        quantum(args.wires, args.quantum, args.samples or 2, args.seed, args.tolerance, args.published, args.scan)
        return
    if args.wires:
        compare(args.wires, args.samples or 4096, args.seed, args.hybrid)
    molecular()


if __name__ == '__main__':
    main()
