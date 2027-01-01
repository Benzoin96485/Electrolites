"""Reproduce the 57Fe switching controls in docs/M3_MOSSBAUER_DYNAMICS.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from benchmarks.magrelax_quadratic import FE
from benchmarks.mossbauer import DATA
from electrolites import magrelax as mr
from electrolites import mossbauer as mb
from electrolites import mossbauer_dynamics as md
from electrolites.efg_hfc import AU_BARN_TO_MHZ

# van Slageren et al., PRB 73, 014422, Tables 1 and 2 (HAL manuscript).
# Shift, QS (both in mm/s), B in T, intermediate to inner intensity ratio.
FE13 = [(.41, -.024, 46.5, 1.8), (.40, -.026, 50., 2.7),
        (.40, -.0008, 43.5, 2.7), (.39, .037, 9.3, 2.7)]
# T in K -> (Gamma, W) in mm/s. Several entries are order-of-magnitude estimates.
FE13_RELAX = {
    2.55: [(.2, .1), (.2, .5), (.5, .3), (.8, .3)],
    3.: [(.2, .3), (.2, .7), (.4, .8), (.5, .5)],
    4.: [(.2, .3), (.2, 1.), (.4, .7), (.5, .5)],
    5.: [(.2, .3), (.2, 1.5), (.4, 1.6), (.5, .8)],
    7.9: [(1., 1.5), (.2, 1.), (.7, 21.), (1., 1.6)],
    13.: [(.8, 2.), (.6, 2.), (.8, 93.), (1., 16.)],
}


def fe13(temperature, x, *, rate_scale=1., gamma_scale=1.):
    parts = []
    for params, relax in zip(FE13, FE13_RELAX[temperature], strict=True):
        center, qs, b, ratio = params
        gamma, w = relax
        c2 = (4-ratio)/(4+ratio)
        axis = [np.sqrt(1-c2), 0., np.sqrt(c2)]
        efg = np.diag([-.5, -.5, 1.])*2*qs*mb.FE57.mhz_per_mm_s/(AU_BARN_TO_MHZ*mb.FE57.q_barn)
        sites = [dict(V=efg, shift_mm_s=center, field_t=[0., 0., sign*b]) for sign in (1, -1)]
        rate = w*md.angular_per_mm_s()*rate_scale
        pop = mr.population([0., 0.], [[0., rate], [0., 0.]], temperature)
        chain = md.Switching.from_population(sites, pop)
        parts.append(chain.spectrum(x, fwhm_mm_s=gamma*gamma_scale, direction=axis))
    return np.stack(parts)


def read_figure(path):
    """Approximate the six overlaid line + symbol traces in Fig. 10."""
    import pypdf
    digest = '154c2447fb65e0083ff8459f83da0f533ace8e65739c0ae2b9c49cdcecaf6fee'
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('the calibration applies only to the documented manuscript')
    img = pypdf.PdfReader(str(path)).pages[24]['/Resources']['/XObject']['/Im1']
    b = np.frombuffer(img.get_data(), dtype='uint8')
    pixels = np.column_stack((b >> 4, b % 16)).reshape((704, 282))
    velocity, signal = [], []
    for x in range(40, 248):
        y = np.flatnonzero(pixels[8:657, x] == 1)+8
        groups = np.split(y, np.where(np.diff(y) > 15)[0]+1)
        centers = [np.median(g) for g in groups if len(g) >= 2]
        if len(centers) == 6:
            # Tick marks at columns 63, 102, 141, 180, 219.
            velocity.append((x-141)*4/39)
            signal.append(centers)
    return np.array(velocity), np.array(signal).T


def compare_figure(path):
    x, y = read_figure(path)
    print('Fig. 10 retained columns', len(x), 'correlations for angular/cyclic, FWHM/HWHM')
    for t, trace in zip(FE13_RELAX, y, strict=True):
        values = []
        for a, g in ((1., 1.), (1./(2*np.pi), 1.), (1., 2.), (1./(2*np.pi), 2.)):
            p = fe13(t, x, rate_scale=a, gamma_scale=g)
            values.append(np.corrcoef(trace, np.array([1, 4, 4, 4]) @ p)[0, 1])
        print('T', t, np.array(values))


def chloride():
    ref = json.loads(DATA.read_text())['fe3cl4.nr']
    field = np.array([.123, .056, .31])
    model = mr.SpinPhononModel.load_npz(FE)
    grid = mr.RamanGrid(0., 800., 400, width=1., backend='cpu')
    result = model.rates(298., field=field, fwhm=10., shape='damped', min_gap=.001, raman=grid)
    print('FeCl4- gap rate', result.gap_rate)
    x = np.linspace(-8., 8., 1601)
    for tag, pop, spins, applied in (
            ('telegraph', mr.population([0., 0.], [[0., 2.e7], [0., 0.]], 298.),
             [[0., 0., 2.5], [0., 0., -2.5]], np.zeros(3)),
            ('six states', result.total, -result.magnetic_moments.T/2, field)):
        profiles = []
        for row in (ref, ref['shared']):
            a = np.asarray(row['A_MHz'])*(mb.FE57.g_ground/.1809)
            chain = md.Switching.from_hyperfine(row['V'], pop, spins, a_mhz=a,
                                                applied_field_t=applied)
            profiles.append(chain.spectrum(x))
        static = md.Switching([dict(V=row['V'], field_t=b, shift_mm_s=0.) for b in chain.field_t],
                              np.zeros_like(pop.generator), pop.equilibrium)
        print('FeCl4-', tag, 'first field T', chain.field_t[0],
              'max difference ORCA/shared', abs(profiles[0]-profiles[1]).max(),
              'max change vs frozen', abs(profiles[1]-static.spectrum(x)).max(),
              'peak heights', profiles[1][find_peaks(profiles[1])[0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fe13', type=Path, help='HAL author manuscript PDF')
    args = parser.parse_args()
    print('MHz per mm/s, rad/s per mm/s', mb.FE57.mhz_per_mm_s, md.angular_per_mm_s())
    for t in FE13_RELAX:
        x = np.linspace(-10., 10., 4001)
        p = fe13(t, x)
        print('Fe13', t, 'component maxima / mm s^-1', [x[find_peaks(s)[0]] for s in p])
    if args.fe13:
        compare_figure(args.fe13)
    chloride()


if __name__ == '__main__':
    main()
