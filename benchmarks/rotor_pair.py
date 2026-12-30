"""Bare mechanical rotor and body-fixed property controls for N₂ and O₂.

python -m benchmarks.rotor_pair [n14 n15 o16 o17] [--gpu] [--refine]
"""
import argparse

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_rotor as vr

# Atomic masses in u from the NIST isotopic composition tables.
# The electronic exchange character is a separate physical input.
ISOTOPE = dict(n14=(14.00307400443, 1, 1),
               n15=(15.00010889888, .5, 1),
               o16=(15.99491461957, 0, -1),
               o17=(16.99913175650, 2.5, -1))
T = np.array([0., .1, 1., 4., 20., 77., 300.])


def model(case):
    mass, spin, sign = ISOTOPE[case]
    return mass, vr.SpinStatistics(nuclear_spin=spin, electronic_parity=sign,
                                  vibrational_parity=1)


def reference(case):
    if case.startswith('o'):
        kind, half, element, spin = scf.UHF, .606, 'O', 2
    else:
        kind, half, element, spin = scf.RHF, .549, 'N', 0
    mol = gto.M(atom=[(element, [0., 0., z]) for z in (-half, half)],
                basis='def2-svp', spin=spin, verbose=0)
    return an.relax(kind(mol).run(conv_tol=1.e-12), tol=1.e-7)


def to_device(mf):
    import cupy as cp
    factory = scf.UHF if mf.mol.spin else scf.RHF
    gpu = factory(mf.mol).to_gpu().run(conv_tol=1.e-12, direct_scf_tol=1.e-15)
    assert isinstance(gpu.mo_coeff, cp.ndarray) and gpu.converged
    np.testing.assert_allclose(gpu.e_tot, mf.e_tot, atol=1.e-9, rtol=0.)
    return gpu


def calculate(mf, case, step=.05, extrapolate=False):
    mass, spin = model(case)
    ff, surface = va.scf_surfaces(mf, 'efg', mass=[mass]*2, step=step, extrapolate=extrapolate)
    avg = va.average_surfaces(ff, surface, T, rotation='quantum', rotor_options={'spin': spin})
    rotor = avg['efg']['rotor']
    # An independent scalar calculation in bond-length coordinates.
    axis = ff['coords'][1]-ff['coords'][0]
    length = np.linalg.norm(axis)
    mu = .5*mass*nist.AMU2AU
    dr = (ff['displacement'][0, 1]-ff['displacement'][0, 0]) @ axis/length
    stretch = dr*rotor['centrifugal'][:, 0]
    expected = 2*rotor['energy']/(length*mu*ff['omega'][0]**2)
    np.testing.assert_allclose(stretch, expected, rtol=1.e-11, atol=0.)
    return dict(frequency=ff['frequency'], rotational=rotor['rotational']*an.CM,
                fraction=rotor['symmetric']['fraction'], angular=rotor['mean_j2'],
                bond_shift=stretch, efg=avg['efg']['centrifugal'], total=avg['efg']['value'])


def compare(a, b):
    return {key: float(abs(a[key]-b[key]).max()) for key in a}


def derivative_errors(mf, case, result):
    """Vary the bond length in the free energy, holding the harmonic spacing fixed."""
    mass, spin = model(case)
    length = np.linalg.norm(mf.mol.atom_coords()[0]-mf.mol.atom_coords()[1])

    def free(r):
        b = 1./(nist.AMU2AU*mass*r*r)
        return vr.ensemble([b]*2, T, spin=spin, rtol=1.e-13)['free_energy']

    analytic = -2*(result['angular'] @ result['rotational'])/(length*an.CM)
    slopes = [(free(length+h)-free(length-h))/(2*h) for h in (.002, .001)]
    slopes.append((4*slopes[1]-slopes[0])/3)
    errors = [float(abs(x-analytic).max()) for x in slopes]
    assert errors[-1] < 1.e-14
    return errors


def spectroscopic_control():
    # Bendtsen (1974), p. 141, Table VII. Insert measured B0 into the
    # ideal rigid rotor and compare *only* the spin factors with the text.
    for case, wave, ratio in [('n14', 1.989574, 2.), ('n15', 1.857624, 1./3.)]:
        spin = model(case)[1]
        r = vr.ensemble([wave/an.CM]*2, [1., 4., 300.], spin=spin)
        sectors = (r['symmetric'], r['antisymmetric'])
        even, odd = sorted(sectors, key=lambda s: s['origin'])
        assert even['spin_weight']/odd['spin_weight'] == ratio
        print(case, 'measured B0', wave, 'spin weight even/odd', ratio,
              'symmetric spin probability (1/4/300 K)', r['symmetric']['fraction'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='*', default=list(ISOTOPE))
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--refine', action='store_true', help='add h=.025 five-point host results')
    args = parser.parse_args()
    if not set(args.case) <= ISOTOPE.keys():
        parser.error('choose among '+', '.join(ISOTOPE))
    spectroscopic_control()
    for name in args.case:
        mf = reference(name)
        print(name, 'E (Eh), <S²>, r (bohr)', mf.e_tot, float(mf.spin_square()[0]),
              np.linalg.norm(mf.mol.atom_coords()[0]-mf.mol.atom_coords()[1]), flush=True)
        result = calculate(mf, name)
        print('omega, B (cm^-1)', result['frequency'][0], result['rotational'][0])
        print('T/K, symmetric pair-spin probability, <N²>, centrifugal dr/bohr, Vzz/au')
        for row in zip(T, result['fraction'], result['angular'].sum(axis=1),
                       result['bond_shift'], result['efg'][:, 0, 2, 2]):
            print(*(f'{x:+.10g}' for x in row))
        if args.refine:
            print(name, 'max |dF/dr - central| Eh/bohr, h=.002/.001 and extrapolated',
                  derivative_errors(mf, name, result))
            fine = calculate(mf, name, step=.025, extrapolate=True)
            print(name, 'max CPU differences from five-point', compare(result, fine))
        if args.gpu:
            device = calculate(to_device(mf), name)
            print(name, 'max CPU-GPU differences', compare(result, device))


if __name__ == '__main__':
    main()
