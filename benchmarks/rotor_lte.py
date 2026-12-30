"""Absolute low-J transition rates and integrated wavenumber absorption.

python -m benchmarks.rotor_lte
python -m benchmarks.rotor_lte --scf [--gpu]
python -m benchmarks.rotor_lte --water [--gpu]
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyscf.data import nist

from benchmarks.rotor_lines import MHZ, setup
from electrolites import anharmonic as an, multipole, rotor_distortion as rd
from electrolites import rotor_lines as rl, rotor_lte as lt
from electrolites.vibrational_rotor import SpinStatistics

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


def d2o():
    """CDMS 020502. Use the three J=1 term values to isolate strengths."""
    e = np.array([12.1170, 0.])
    f = np.array([316799.8100, 607349.4490])
    # The lower para energy and the two measured gaps fix B+C, A+C, A+B.
    x, y = e[0]*29979.2458, f[1]
    z = x+f[0]
    b = np.array([y+z-x, x+z-y, x+y-z])/(2*MHZ)
    mu = 1.85506
    s = rl.spectrum(dict(rotational=b), [0., mu/nist.AU2DEBYE, 0.], 1,
                    exchange_axis=1, distortion=False)
    spin = SpinStatistics('2H', exchange_axis=1, electronic_parity=1, vibrational_parity=1)
    # CDMS Q and weights use 2:1. Restore the common factor of three.
    p = lt.absorption(s, 300., spin=spin, partition=3*349.6395)
    # Independent CDMS equation 2 with its rounded coefficient and the
    # reduced spin weights. For the two J=1 lines S/mu^2 = 3/2 and 1.
    x = 4.16231e-5*f*mu**2*np.array([1.5, 2.])/349.6395
    x *= np.exp(-1.43877688*e/300)*(-np.expm1(-1.43877688*f/29979.2458/300))
    return dict(logged=np.array([-2.0421, -1.3365]), computed=np.log10(p['intensity']*CATALOG),
                replay=np.log10(x), lines=s, result=p)


def separated():
    """CDMS 020102 and 020202 use separate origins for the two spin species."""
    spin = SpinStatistics('2H', exchange_axis=1, electronic_parity=1, vibrational_parity=1)
    q = dict(ortho=6*np.array([1.0090, 116.1527]), para=3*np.array([3.1443, 123.1026]))
    s = d2o()['lines']
    eq, ortho, para = (lt.absorption(s, [5., 300.], partition=q,
                                     spin=replace(spin, ortho_fraction=f))
                      for f in (None, 1., 0.))
    # Combining pure spectra selects the only line of each species.
    pure = ortho['intensity']+para['intensity']
    return dict(ground=eq['partition']/3., computed=np.log10(pure[1]*CATALOG),
                logged=np.array([-1.5635, -1.1590]), cold=eq['intensity'][0])


def water(deuterated=False, gpu=False, checkpoint=None):
    """Six independent isolated fundamentals for the two water isotopologues."""
    mf, kw = setup('h2o', gpu)
    if gpu:
        import cupy as cp
        assert isinstance(mf.mo_coeff, cp.ndarray)
    if deuterated:
        kw['mass'] = [15.99491462, 2.014101778, 2.014101778]
    if checkpoint is not None:
        name = ('d2o' if deuterated else 'h2o')+('-gpu' if gpu else '-cpu')
        kw['checkpoint'] = Path(checkpoint)/name
    mf.conv_tol_grad = 1.e-11
    ff = an.force_field(mf, **kw)
    spin = lt.water_pair(ff, electronic_parity=1)
    assert spin.isotope == ('2H' if deuterated else '1H')
    terms = rd.tensor(ff)
    sign = np.where(np.arange(3) == spin.exchange_axis, 1, -1)
    odd = np.einsum('a,b,c,d->abcd', sign, sign, sign, sign) < 0
    moments = an.vpt2(ff)['moment'][:3] @ terms['axes']
    char = np.where(np.arange(3) == spin.odd_mode, -1, 1)
    wrong = np.where(sign == char[:, None], 0., moments)
    print('GPU' if gpu else 'CPU', spin.isotope, 'forbidden tau, dipole fractions',
          abs(terms['tau'][odd]).max()/abs(terms['tau']).max(),
          (np.linalg.norm(wrong, axis=1)/np.linalg.norm(moments, axis=1)).max(), flush=True)
    spectra = []
    for mode in range(3):
        lines = rl.fundamental(ff, mode, 2, exchange_axis=spin.exchange_axis, strength_tol=1.e-10)
        p = lt.absorption(lines, [0., 5., 20.], partition='model', spin=spin)
        spectra.append((lines, p))
    return spectra


def compare_water(gpu, checkpoint):
    for deut in (False, True):
        reference = water(deut, checkpoint=checkpoint)
        spectra = water(deut, True, checkpoint) if gpu else reference
        for mode, (s, p) in enumerate(spectra):
            print('D2O' if deut else 'H2O', mode, 'lines', len(s['strength']),
                  'ortho', p['ortho'].sum(), 'I at 0, 5, 20 K',
                  p['intensity'].sum(axis=1), flush=True)
            if gpu:
                t, q = reference[mode]
                np.testing.assert_equal(p['ortho'], q['ortho'])
                for key in ('lower', 'upper', 'branch'):
                    np.testing.assert_equal(s[key], t[key])
                for key in ('partition', 'einstein_a', 'intensity'):
                    error = abs(p[key]-q[key]).max()/q[key].max()
                    print('CPU/GPU', key, 'max error relative to peak', error, flush=True)
                    assert error < 1.e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scf', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--water', action='store_true')
    parser.add_argument('--checkpoint', help='directory for independent --water force fields')
    args = parser.parse_args()
    x = ocs()
    print('OCS, 300 K, J_upper, log10(I), catalog, direct A, LAMDA A, JPL replay (s^-1)')
    for j in range(10):
        print(j+1, *(x[key][j] for key in ('computed', 'logged', 'direct', 'published', 'replay')))
    print('fraction of 300 K partition in J <= 10', x['coverage'])
    y = d2o()
    print('D2O, 300 K, log10(I), CDMS eq. 2, catalog')
    for row in zip(y['computed'], y['replay'], y['logged']):
        print(*row)
    z = separated()
    print('D2O separate spin sums, combined reduced Q(5, 300 K)', z['ground'])
    print('D2O pure spin species, log10(I), separate catalogs', z['computed'], z['logged'])
    print('D2O equilibrium 5 K intensities (cm/molecule)', z['cold'])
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
    if args.water:
        compare_water(args.gpu, args.checkpoint)


if __name__ == '__main__':
    main()
