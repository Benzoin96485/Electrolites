"""MnF2 multi-shell exchange and synthetic crystals of ab initio NH2 doublets."""
from itertools import product

import numpy as np

from benchmarks.aniso_dipolar_lattice import BCT, radical, spin_only, tetragonal
from electrolites import aniso_dipolar_lattice as dl, aniso_ins as ins
from electrolites.aniso_spin_wave import SpinWave

# arXiv:2509.07087, Eq. S19, in meV. The paper takes positive J for AFM.
J_MEV = (-.075, .287, -.012, -.001, .008, .001, -.006, -.002)


def manganese(q):
    """Mn2+ radial form factor from Eq. S17."""
    return ins.form_factor(q, [.422, 17.684, .5948, 6.005, .0043, -.609, -.0219])


def mnf2_bonds(parameters=J_MEV):
    """Fig. S7, one representative per bond of the primitive cell."""
    j1, j2, j3, j4, j5, j6, j7a, j7b = -np.asarray(parameters)/ins.MEV_PER_CM
    bonds = []
    for i, (ja, jb) in enumerate([(j7a, j7b), (j7b, j7a)]):
        bonds.extend([(i, i, (0, 0, 1), j1), (i, i, (0, 0, 2), j6),
                      (i, i, (1, 1, 0), ja), (i, i, (1, -1, 0), jb)])
        for x, y in [(1, 0), (0, 1)]:
            bonds.append((i, i, (x, y, 0), j3))
            for z in (-1, 1):
                bonds.append((i, i, (x, y, z), j4))
    for x, y in product((-1, 0), repeat=2):
        for z, j in [(-1, j2), (0, j2), (-2, j5), (1, j5)]:
            bonds.append((0, 1, (x, y, z), j))
    return bonds


def mnf2(*, parameters=J_MEV, dipolar=True, domain=1, **options):
    m = spin_only(2.5)
    lattice = dl.DipolarLattice(tetragonal(4.87, 3.31), BCT, models=[m, m], **options)
    order = domain*np.array([[0., 0., 1.], [0., 0., -1.]])
    return SpinWave(lattice, mnf2_bonds(parameters), order=order, dipolar=dipolar)


def molecular():
    """Illustrative exchange constants in cm^-1. Both local states come from CAS."""
    return SpinWave(radical(), [(0, 1, (0, 0, 0), .003), (0, 1, (-1, 0, 1), -.001)],
                    field_t=[.3, .2, .5], dipolar=True)


def report():
    for label, options in [('S19', {}), ('reverse domain', dict(domain=-1)),
                           ('equal J7', dict(parameters=(*J_MEV[:6], -.004, -.004))),
                           ('exchange alone', dict(dipolar=False))]:
        sw = mnf2(**options)
        print(label, 'moments', sw.moment_mu_b[:, 2], 'energy cm^-1', sw.product_energy_cm)
        for q in [(0, 0, 1), (1, 1, 0), (.25, .25, 1), (.35, .35, 1),
                  (.5, .5, 1), (.5, .5, 0), (.25, 0, 1)]:
            if sw.modes(q).zero_count:
                print(q, 'Goldstone')
                continue
            lines = sw.neutron(q, form_factors=manganese)
            mask = lines.intensity_mu_b2 > 1.e-8
            axis = lines.q_inv_angstrom/np.linalg.norm(lines.q_inv_angstrom)
            contrast = (lines.chiral_mu_b2[mask] @ axis)/lines.intensity_mu_b2[mask]
            print(q, 'meV', lines.transfer_mev[mask], 'mu_B^2', lines.intensity_mu_b2[mask],
                  'chiral/total', contrast)
    sw = molecular()
    print('NH2 moments', sw.moment_mu_b, 'residual', sw.residual)
    for q in [(0, 0, 1), (1/3, .5, 0), (.5, 0, .5)]:
        lines = sw.neutron(q)
        print(q, 'cm^-1', lines.transfer_cm, 'mu_B^2', lines.intensity_mu_b2)


if __name__ == '__main__':
    report()
