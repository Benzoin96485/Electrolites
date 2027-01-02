"""Nuclear relaxation from measured NMRD parameters, CAS and spin-phonon models."""
import argparse
from itertools import product

import numpy as np

from benchmarks.aniso_eseem import amidogen
from benchmarks.magrelax_quadratic import FE
from electrolites import aniso, magrelax, pnmr
from electrolites import pnmr_relaxation as pr

# Martinelli et al. Table 1. tau_M/ns, tau_R/ps, tau_V/ps, Delta^2/10^19 s^-2
PARAMETERS = {'PBA': (69., 115., 36., 1.48), 'F2PBA': (100., 112., 40., 1.14)}
EXPERIMENT = {'PBA': (6.24, .21), 'F2PBA': (5.8, .35)}
SPREAD = {'PBA': (19., 5., 5., .35), 'F2PBA': (23., 6., 7., .36)}
FIELD = [.123, .056, .31]


def gadolinium(name, proton_mhz, *, sidebands=True, common_decay=False):
    return _gd(PARAMETERS[name], proton_mhz, sidebands, common_decay)


def _gd(parameters, proton_mhz, sidebands, common_decay):
    tm, tr, tv, delta = parameters
    b = np.asarray(proton_mhz)*2*np.pi*1.e6/pr._gamma(pr.PROTON_G)
    times = pr.transient_zfs(b, 3.5, delta2_s2=delta*1.e19, tau_v_s=tv*1.e-12, g=2.)
    solution = pr.solomon(b, 3.5, distance_angstrom=3., rotation_s=tr*1.e-12,
                          electron=times, residence_s=tm*1.e-9, g=2., sidebands=sidebands)
    if common_decay:
        times = pr.ElectronTimes(times.t1_s, times.t1_s)
    outer = pr.outer_sphere(b, 3.5, closest_angstrom=4., diffusion_m2_s=2.24e-9,
                            electron=times, g=2.)
    return solution.inner_sphere(1), outer


def sensitivity(name):
    """Parameter corners and the distance needed if only that distance changed."""
    times = PARAMETERS[name]
    totals = []
    for signs in product([-1., 1.], repeat=4):
        params = np.array(times)+np.array(signs)*SPREAD[name]
        inner, outer = _gd(params, 20., True, False)
        totals.append(inner.r1+outer.r1)
    inner, outer = gadolinium(name, 20.)
    y, err = EXPERIMENT[name]
    target = y+err*np.array([1., 0., -1.])-outer.r1
    lifetime = 55500*times[0]*1.e-9
    distance = 3.*((1./target-lifetime)/(1./inner.r1-lifetime))**(1./6.)
    return np.array([min(totals), max(totals)]), distance


def radical():
    """A bound proton in NH2 with an illustrative 5 ps correlation time."""
    r = amidogen()
    m = aniso.SpinOrbitModel.from_qdpt(r)
    a = pnmr.cas_hyperfine(r, 1, pr.PROTON_G)
    return pr.ElectronicNoise.exponential(m, a, 298., [0., 0., 9.4], correlation_s=5.e-12)


def iron(*, intervals=0, backend='cpu', temperature=298., scale=3.):
    """A distant trial proton probing six FeCl4- levels."""
    model = magrelax.SpinPhononModel.load_npz(FE)
    op = pr.point_dipole(model.moment, scale*np.array([15., 8., -10.]))
    grid = magrelax.RamanGrid(0., 800., intervals, width=1., backend=backend) if intervals else None
    return pr.ElectronicNoise.from_spin_phonon(
        model, op, temperature, FIELD, fwhm=10., min_gap=.001, shape='damped', raman=grid)


def report(backend='cpu'):
    x = [.01, .1, 1., 10., 20., 100., 400.]
    print('Proton frequency / MHz', x)
    for name in PARAMETERS:
        inner, outer = gadolinium(name, x)
        print(name, 'r1 inner', inner.r1, 'outer', outer.r1, 'total', inner.r1+outer.r1)
        print('r2 total', inner.r2+outer.r2, '20 MHz experimental r1', EXPERIMENT[name])
        print('parameter corners, equivalent distances (A)', sensitivity(name))
        a, b = gadolinium(name, 20., sidebands=False, common_decay=True)
        print('20 MHz common outer decay and collapsed sidebands, r1', a.r1+b.r1)
    z = radical()
    print('NH2', z.rates(pr.PROTON_G))
    try:
        iron(temperature=20., scale=1.).rates(pr.PROTON_G)
    except ValueError as error:
        print("FeCl4- shorter distance, 20 K", error)
    for count in [0, 200, 400, 800]:
        noise = iron(intervals=count, backend=backend)
        print('FeCl4-', count, 'minimum positive rate',
              min(noise.decay_per_s[noise.decay_per_s > 0]))
        print(noise.rates(pr.PROTON_G))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    report(parser.parse_args().backend)
