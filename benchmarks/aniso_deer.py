"""Four-pulse DEER with two SOC doublets and a published NO–NO ruler trace."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks.aniso_dipolar_lattice import spin_only
from benchmarks.aniso_eseem import amidogen
from electrolites import aniso, aniso_deer as deer
from electrolites.aniso_endor import MUB_MHZ_T

X, Y, Z = np.eye(3)
OFFSETS = (-80., 80.)
RAW_HASH = 'aa1c908ffda50e7004ab60a76c4830e68a4aa4b123afbb9d1ad0a2f5b84fbe7a'


def ruler(distance_nm=2., *, exchange=0., g=aniso.GE):
    model = spin_only(.5, g)
    a = aniso.Center(model, 2, 0*Z)
    b = aniso.Center(model, 2, distance_nm*10/nist.BOHR*Z)
    return deer.Pair(a, b, exchange=exchange)


def molecular():
    """A trial 2.8 nm packing of two SOC doublets, with a 0.04 MHz exchange."""
    model = aniso.SpinOrbitModel.from_qdpt(amidogen())
    xyz = 2.8*10/nist.BOHR*Z
    a = aniso.Center(model, 2, 0*Z)
    b = aniso.Center(model, 2, xyz)
    r = Rotation.from_rotvec([.35, .71, -.26]).as_matrix()
    return deer.Pair(a, b.rotated(r, origin=xyz), exchange=.04/deer.MHZ_PER_CM)


def shaped(frequencies, *, steps=32):
    def gaussian(angle):
        return deer.Pulse(angle, .032, .0136, steps=steps)

    return deer.Experiment(*frequencies, .8, 2., 50., first=gaussian(np.pi/2),
                           refocus=gaussian(np.pi), pump=gaussian(np.pi))


def teucher_trace(path):
    """Read only the pinned complex Bruker samples from Fig. 4a."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != RAW_HASH:
        raise ValueError('expected the NONO 50K Fig. 4a .DTA file')
    trace = np.frombuffer(raw, dtype='>c16')
    return .008*np.arange(280), trace


def compare_trace(path):
    t, y = teucher_trace(path)
    for i, width, points in [(1, .04, 257), (1, .04, 513), (0, .04, 257),
                             (8, .04, 257), (1, 0., 257)]:
        fit = deer.fit_ruler(t[i:], y[i:], distance_nm=2., refocus_us=.52,
                             width_nm=width, points=points)
        print('Fig 4a first index', i, 'quadrature', points,
              'r, sigma (nm)', fit.distance_nm, fit.width_nm,
              'depth', fit.depth, 'rate per us', fit.decay_per_us,
              't0 (us)', fit.refocus_us, 'relative RMS', fit.relative_rms)


def report():
    b = .345
    t = np.linspace(-.1, .4, 51)
    freq = b*MUB_MHZ_T*aniso.GE+np.array(OFFSETS)
    ideal = deer.Experiment(*freq, .8, 2., 50.)
    print('D in MHz nm^3', deer.D_MHZ_NM3)
    for order in [17, 35, 59, 83]:
        echo = ideal.powder(ruler(), t, b, offsets_mhz=OFFSETS, order=order, rolls=1)
        print('ideal order', order, 'max Fresnel error',
              np.max(abs(echo.normalized.real-deer.kernel(t, 2.)[:, 0])))
    pair = molecular()
    z = pair.packet(b*Z, X, offsets_mhz=OFFSETS)
    print('NH2 along z', z)
    for field, x in [(b*Z, X), (b*X, Y), (b*Y, Z)]:
        for steps in [16, 32, 64]:
            v = shaped(z.frequencies_mhz, steps=steps).crystal(pair, t, field, x, offsets_mhz=OFFSETS)
            print(field, steps, 'reference', v.reference, 'normalized', v.normalized[::10])
    for order in [17, 35, 47, 59]:
        v = shaped(z.frequencies_mhz).powder(pair, t, b, offsets_mhz=OFFSETS, order=order)
        print('NH2 order', order, 'reference', v.reference, 'max mixing', v.max_mixing,
              'max leakage', v.max_leakage, 'normalized', v.normalized[::10])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace', help='path to published Teucher et al. NO–NO .DTA')
    args = parser.parse_args()
    if args.trace:
        compare_trace(args.trace)
    report()
