"""Absolute low-J transition rates and integrated wavenumber absorption.

python -m benchmarks.rotor_lte
python -m benchmarks.rotor_lte --scf [--gpu]
"""
import argparse

import numpy as np
from pyscf.data import nist

from benchmarks.rotor_lines import MHZ, setup
from electrolites import multipole, rotor_distortion as rd, rotor_lines as rl, rotor_lte as lt

# MHz per cm^-1 times nm^2 per cm^2.
CATALOG = 2.99792458e18


def ocs_lines(max_j=10):
    """Maki 1974 ground state Hamiltonian with the CDMS 060503 dipole."""
    b, d = 6081.492439/MHZ, 1.301789e-3/MHZ
    tau = -4*d*np.einsum('ab,cd->abcd', np.eye(2), np.eye(2))
    return rl.spectrum(dict(rotational=[b]*2, tau=tau), .7152/nist.AU2DEBYE, max_j)


def ocs():
    """Ground-state OCS. See M3_ROTOR_LTE.md for the catalog versions."""
    # The ten log10 intensities in nm^2 MHz agree between CDMS 060503
    # and JPL 60001. The tabulated partition sums differ.
    logged = np.array([-6.3104, -5.4085, -4.8824, -4.5105, -4.2236,
                       -3.9907, -3.7954, -3.6277, -3.4815, -3.3522])
    s = ocs_lines()
    x = lt.absorption(s, 300., partition=1028.6544)
    # Radiative data from LAMDA, ocs-h2.dat. Only the first ten lines.
    published = np.array([3.5694e-9, 3.4272e-8, 1.2391e-7, 3.0462e-7, 6.0845e-7,
                          1.0676e-6, 1.7139e-6, 2.5802e-6, 3.6973e-6, 5.0991e-6])
    # Replay the JPL intensities with the independent CDMS conversion
    # equation 5, using JPL frequencies in MHz and lower energies in cm^-1.
    f = np.array([12162.979, 24325.927, 36488.813, 48651.6043, 60814.27,
                  72976.7794, 85139.121, 97301.2085, 109463.063, 121624.638])
    e = np.array([0., .4057, 1.2171, 2.4343, 4.0571,
                  6.0857, 8.5199, 11.3598, 14.6055, 18.2568])
    difference = np.exp(-1.43877688*e/300)*(-np.expm1(-1.43877688*f/29979.2458/300))
    replay = 2.7964e-16*10**logged*f**2*1028.253/(2*np.arange(1, 11)+1)/difference
    return dict(logged=logged, computed=np.log10(x['intensity']*CATALOG),
                direct=x['einstein_a'], published=published, replay=replay,
                coverage=x['model_partition']/x['partition'])


def convergence(gpu=False, cutoffs=(4, 6, 8, 10)):
    """Use the same HDO equilibrium Hessian and dipole for every cutoff."""
    mf, kw = setup('hdo', gpu)
    if gpu:
        import cupy as cp
        assert isinstance(mf.mo_coeff, cp.ndarray)
    terms = rd.from_scf(mf, **kw)
    mu = multipole.moments(mf)['dipole']  # Neutral, hence independent of origin.
    for j in cutoffs:
        spectrum = rl.spectrum(terms, mu, j, frame='cartesian', strength_tol=1.e-10)
        data = lt.absorption(spectrum, [0., 5., 20., 300.], partition='model', spin_weight=6)
        yield spectrum, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scf', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    x = ocs()
    print('OCS, 300 K, J_upper, log10(I), catalog, direct A, LAMDA A, JPL replay (s^-1)')
    for j in range(10):
        print(j+1, *(x[key][j] for key in ('computed', 'logged', 'direct', 'published', 'replay')))
    print('fraction of 300 K partition in J <= 10', x['coverage'])
    if args.scf or args.gpu:
        for lines, p in convergence(args.gpu):
            cutoff = lines['levels']['j'].max()
            print('HDO, J <=', cutoff, 'number of lines', lines['strength'].size)
            print('T (K), Q, edge probability, integrated I (cm/molecule)')
            for values in zip(p['temperature'], p['partition'], p['edge_population'],
                              p['intensity'].sum(axis=1)):
                print(*values)
            if cutoff == 4:
                print('from J=0, wavenumber, A, I at 5 K')
                for j in np.flatnonzero(lines['lower'] == 0):
                    print(lines['wavenumber'][j], p['einstein_a'][j], p['intensity'][1, j])


if __name__ == '__main__':
    main()
