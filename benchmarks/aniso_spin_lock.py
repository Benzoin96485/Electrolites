"""Rotating-frame spin magnetometry from tensor-derived Hamiltonians."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from benchmarks.aniso_odmr import RATES, Triplet, hf, Z, MUB_MHZ_T
from electrolites.aniso_odmr import ODMR
from electrolites.aniso_pulsed_odmr import PulsedODMR
from electrolites.aniso_spin_lock import (
    SpinLock, Passage, coherent, detection_limit, noise_density,
)


SLOPE = 28030.
NUTATION = .0461
LOCK = 7.5
MW = np.sqrt(2.)/SLOPE
# Field values in nT (effective rotating amplitude) and lock durations in µs.
SETTINGS = [(1300., 15.), (210., 100.), (160., 100.), (120., 100.),
            (82., 100.), (41., 300.)]


def nv(*, initial=None, field=.017*Z, offset=0.):
    """Isolate the nominal m_s=0 to +1 branch with the optical axis along z."""
    def level(d):
        return Triplet([0., 0., d/hf.MHZ_PER_CM], SLOPE/MUB_MHZ_T)

    om = ODMR(level(2870.), level(1420.), RATES, field)
    study = PulsedODMR(om, 15., (0., .35), initial=initial)
    return SpinLock(study, 2870.+.017*SLOPE+offset, Passage(12.*MW))


def width(nutation, duration):
    """Exact first half-height crossing of the central dressed-state lobe."""
    def central(detuning):
        length = duration*np.hypot(nutation, detuning)
        return np.sinc(length)**2-.5*np.sinc(duration*nutation)**2

    if nutation*duration >= 1.:
        raise ValueError('expected a single central lobe')
    return 2*brentq(central, 0., np.sqrt(duration**-2-nutation**2))


def profiles(backend):
    t = np.arange(0., 60.01, 3.)
    theory = coherent(t, LOCK, LOCK, NUTATION)
    pure = nv(initial=np.diag([0., 1., 0.]))
    optical = nv()
    controls = dict(backend=backend, ramp_steps=256, rf_steps=256)
    # The probe is longitudinal, so its effective nutation is half
    # the peak modulation of the |0> to |+1> transition energy.
    probe = 2.*NUTATION/SLOPE
    fine = pure.run(t, LOCK*MW, LOCK, probe, **controls)
    normal = pure.run(t, LOCK*MW, LOCK, probe, backend=backend)
    weak = pure.run(t, LOCK*MW, LOCK, probe/2., **controls)
    measured = optical.run(t, LOCK*MW, LOCK, probe, **controls)
    p = fine.density[:, 0, 0].real
    print('equivalent RF, longitudinal peak µT', probe*5.e5, probe*1.e6)
    print('pure max error against coherent, 128 to 256 steps, half-field error',
          max(abs(p-theory)), max(abs(p-normal.density[:, 0, 0].real)),
          max(abs(weak.density[:, 0, 0].real-theory)))
    print('optical photon range', min(measured.photons), max(measured.photons))
    scan = np.linspace(7.45, 7.55, 101)
    field = 41.e-9
    flip = pure.run(300., scan*MW, LOCK, 2.*field, **controls)
    z = flip.density[:, 0, 0].real
    print('41 nT nominal lock peak MHz', scan[z.argmax()], 'p', z.max())
    return dict(oscillation=np.array([t, theory, p, weak.density[:, 0, 0].real, measured.photons]),
                narrow=np.array([scan, z, coherent(300., scan, LOCK, field*SLOPE)]))


def diagnostics():
    for field, t in SETTINGS:
        q = field*SLOPE*1.e-9
        print('field nT, weak and finite widths kHz', field, 1.e3*width(0., t), 1.e3*width(q, t))
    # SI Table 1. Eq. 22 approximates the measurement time by the lock time.
    t, total, counts, collected, sigma = np.array(
        [[15., 145., 9700., .0021, .029], [300., 840., 10200., .0039, .020]]).T
    predicted_counts = total*1.e6*collected/t
    for tag, noise in [('reported counts', 1./(.31*np.sqrt(counts))),
                       ('Eq. 22', 1./(.31*np.sqrt(predicted_counts))), ('Eq. 24', sigma)]:
        print(tag, 'effective nT', 1.e9*detection_limit(t, noise, .45, SLOPE))
    print('T1 implied GHz noise nT/√Hz', 1.e9*np.sqrt(2./.0034)/(2*np.pi*SLOPE*1.e6))
    print('T1rho noise nT/√Hz, no T1, common T1',
          1.e9*noise_density([2200., 1200.], SLOPE),
          1.e9*noise_density([2200., 1200.], SLOPE, t1_us=3400.))


def molecular(backend):
    from benchmarks.aniso_odmr import nh_tensors, resonances, triplet

    ref, calc = nh_tensors()
    carrier = resonances(ref, .005)[1]
    es = triplet(1420., nuclei=(hf.Nucleus(1., .403761, 0.),))
    scan = np.linspace(7.2, 7.8, 31)
    curves = []
    for gs in (ref, calc):
        om = ODMR(gs, es, RATES, .005*Z, nuclear_reset_per_us=.05)
        study = PulsedODMR(om, 20., (0., .3))
        model = SpinLock(study, carrier, Passage(12.*MW))
        values = []
        for steps in (128, 256):
            out = model.run(15., scan*MW, LOCK, [2.6e-6], backend=backend,
                            ramp_steps=steps, rf_steps=steps)
            values.append(out.photons)
        zero = model.run(15., scan*MW, LOCK, 0., backend=backend, ramp_steps=256)
        change = zero.photons-values[-1]
        peak = np.argmax(abs(change))
        print('NH carrier MHz, peak setting MHz, max photon change, refinement',
              carrier, scan[peak], change[peak], max(abs(values[0]-values[1])))
        curves.extend([zero.photons, *values, change])
    print('NH max difference in optical changes', max(abs(curves[3]-curves[7])))
    return np.array([scan, *curves])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--preprint', type=Path)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--nh', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.journal and not args.preprint:
        parser.error("supply --preprint for comparison with --journal")
    diagnostics()
    result = profiles(args.backend)
    if args.nh:
        result['nh'] = molecular(args.backend)
    if args.preprint:
        from benchmarks.aniso_spin_lock_figures import compare

        result.update(compare(args.preprint, args.journal))
    if args.output:
        np.savez(args.output, **result)


if __name__ == '__main__':
    main()
