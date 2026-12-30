"""Low-J spectroscopic and electronic checks for rotor_lines.

python -m benchmarks.rotor_lines
python -m benchmarks.rotor_lines --scf [--gpu] [--vpt2]
"""
import argparse

import numpy as np
from pyscf.data import nist

from benchmarks.rotor_distortion import rows
from benchmarks.vpt2 import reference
from electrolites import anharmonic as an
from electrolites import rotor_distortion as rd
from electrolites import rotor_lines as rl
from electrolites import vibrational_average as va
from electrolites.multipole import moments

# Use the same hartree to wavenumber convention as the returned lines.
# The ratio of MHz to cm^-1 is fixed by the exact speed of light.
MHZ = an.CM*(nist.LIGHT_SPEED_SI/1.e4)


def ocs():
    """16O12C32S. Maki (1974) Tables 1, 2 and 5, DOI 10.1063/1.3253139."""
    j = np.array([1, 2, 3, 4, 6, 10])
    observed = np.array([12162.972, 24325.930, 36488.8128, 48651.64, 72976.796, 121624.638])
    uncertainty = np.array([.030, .020, .0020, .30, .020, .010])
    b, d = 6081.492439/MHZ, 1.301789e-3/MHZ
    mu = .71519/nist.AU2DEBYE
    terms = dict(rotational=[b, b], tau=-4*d*np.einsum('ab,cd->abcd', np.eye(2), np.eye(2)))
    rigid = rl.spectrum(terms, mu, j.max(), distortion=False)
    lines = rl.spectrum(terms, mu, j.max())
    return dict(j=j, observed=observed, uncertainty=uncertainty,
                rigid=rigid['energy'][j-1]*MHZ, quartic=lines['energy'][j-1]*MHZ,
                strength=lines['strength'][j-1]*nist.AU2DEBYE**2)


def setup(name, gpu=False):
    if name in ('h2o', 'hdo'):
        mass = None if name == 'h2o' else [15.99491462, 1.007825032, 2.014101778]
        return reference(rows()['h2o'], gpu), dict(mass=mass)
    if name == 'hcn':
        return reference(rows()['hcn'], gpu), dict(gradient_tol=1.e-3)
    raise ValueError(name)


def electronic(name, gpu=False, vpt2=False):
    mf, kw = setup(name, gpu)
    if gpu:
        import cupy as cp
        assert isinstance(mf.mo_coeff, cp.ndarray)
    if vpt2:
        ff = an.force_field(mf, **kw)
        t = rd.tensor(ff)
        mu = va.dipole(ff, moments(mf)['dipole'])['value']
        b = an.vpt2(ff)['rotational_0']/an.CM
    else:
        t, mu, b = rd.from_scf(mf, **kw), moments(mf)['dipole'], None

    def calc(distortion):
        return rl.spectrum(t, mu, 2, frame='cartesian', rotational=b,
                           distortion=distortion, strength_tol=1.e-10)

    return calc(False), calc(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scf', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--vpt2', action='store_true', help='also average B and the dipole for H2O/HDO')
    args = parser.parse_args()
    data = ocs()
    print('OCS, MHz and debye squared')
    print(*data.keys())
    for row in zip(*data.values(), strict=True):
        print(*row)
    if args.scf or args.gpu or args.vpt2:
        for name in ('h2o', 'hdo', 'hcn'):
            for averaged in ([False, True] if args.vpt2 and name != 'hcn' else [False]):
                rigid, raw = electronic(name, args.gpu, averaged)
                print(name, 'averaged' if averaged else 'equilibrium',
                      'rotational constants (cm^-1)', raw['rotational']*an.CM, flush=True)
                print('max quartic fraction', raw['quartic_fraction'].max())
                print('lower, upper, delta_j, rigid and quartic (cm^-1), strength (e bohr)^2')
                # Matching by level index is safe in these low-J examples
                # only. The general spectrum makes no such assignment.
                lookup = dict(zip(zip(rigid['lower'], rigid['upper']), rigid['wavenumber']))
                for i, k, dj, w, s in zip(*(raw[key] for key in (
                        'lower', 'upper', 'delta_j', 'wavenumber', 'strength')), strict=True):
                    print(i, k, dj, lookup.get((i, k)), w, s, flush=True)


if __name__ == '__main__':
    main()
