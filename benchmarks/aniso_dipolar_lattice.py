"""Dipolar lattice checks against direct sums, crystals and a CAS doublet."""
import numpy as np
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks.aniso_eseem import amidogen
from electrolites import aniso, aniso_dipolar_lattice as dl

BCT = np.array([[0., 0., 0.], [.5, .5, .5]])
NEEDLE = [.5, .5, 0.]
PLATE = [0., 0., 1.]


def tetragonal(a, c):
    return aniso.CrystalCell([a, a, c, 90., 90., 90.])


def mn12(boundary='sphere', **options):
    """Mn12 acetate. 20 Bohr magnetons per molecule at saturation."""
    cell = tetragonal(17.319, 12.388)
    return dl.DipolarLattice(cell, BCT, demagnetization=boundary, **options)


def mn12_sphere(radius_angstrom):
    """Independent shell sum over a spherical truncation of the bare interaction."""
    a, c = 17.319, 12.388
    radii = np.atleast_1d(radius_angstrom)
    total = np.zeros(len(radii))
    nx = int(max(radii)/a)+1
    nz = int(max(radii)/c)+1
    for shift in [0., .5]:
        x = (np.arange(-nx, nx+1)+shift)*a
        z = (np.arange(-nz, nz+1)+shift)*c
        xy = (x[:, None]**2+x**2).ravel()
        for height in z:
            d2 = xy+height**2
            for j, r in enumerate(radii):
                u = d2[(d2 > 0.) & (d2 <= r*r)]
                total[j] += np.sum((3*height**2-u)/u**2.5)
    return a*a*c*total


def spin_only(j, g=2.):
    s = aniso._spin(j)
    return aniso.SpinOrbitModel(np.zeros(len(s[0])), s, (g-aniso.GE)*s)


def mnf2(ratio=.6793, **options):
    """Two Mn(II) sublattices in the conventional rutile cell."""
    a = 4.8734
    m = spin_only(2.5)
    return dl.DipolarLattice(tetragonal(a, a*ratio), BCT, models=[m, m], **options)


def radical():
    """Artificial two-site packing using calculated amidogen spin-orbit states."""
    r = amidogen()
    model = aniso.SpinOrbitModel.from_qdpt(r)
    cell = aniso.CrystalCell([7.8, 8.4, 10.2, 73., 82., 64.])
    xyz = cell.cartesian_angstrom([[.13, .61], [.27, .71], [.32, .82]]).T/nist.BOHR
    rot = Rotation.from_rotvec([.2, -.4, .1]).as_matrix()
    first = aniso.Center(model, 2, xyz[0])
    second = aniso.Center(model, 2, xyz[1]).rotated(rot, origin=xyz[1])
    return dl.DipolarLattice.from_centers(cell, [first, second])


def report():
    cubic = dl.DipolarLattice(tetragonal(1., 1.), [[0., 0., 0.]])
    for q in [dl.GAMMA, [.5, 0., 0.], [.5, .5, 0.], [.5, .5, .5]]:
        print('SC', q, 'Johnston tensor diagonal', np.diag(-cubic.tensor(q)[0, 0]).real)
    for ratio in [.6793, 3.3103/4.8734]:
        lattice = mnf2(ratio)
        d = -4.8734**3*lattice.tensor()
        print('MnF2', ratio, 'FM', np.diag(d[0, 0]+d[0, 1]),
              'AFM', np.diag(d[0, 0]-d[0, 1]))
        result = lattice.uniform([[0., 0., 5.], [0., 0., -5.]])
        print('AFM per cell cm^-1', result.energy_cm, 'field T', result.field_t[:, 2])
        print('dipolar instability K', lattice.critical_temperature(.01, 30.).temperature)
    for boundary in ('sphere', NEEDLE, PLATE):
        lattice = mn12(boundary)
        volume = lattice.cell.volume_angstrom3
        dzz = -volume*lattice.tensor()[0, :, 2, 2].sum()
        result = lattice.uniform([[0., 0., 20.]]*2)
        print('Mn12', boundary, 'Dzz', dzz, 'Bz mT', 1000*result.field_t[:, 2])
    radii = [100., 250., 500., 1000., 2000.]
    print('Mn12 sphere radius A', radii, 'Dzz', mn12_sphere(radii))
    crystal = radical()
    for q in [dl.GAMMA, [1./3, .5, 0.], [.5, 0., .5]]:
        result = crystal.instability(.05, q)
        print('NH2 synthetic lattice q', q, 'feedback at 50 mK', result.largest_eigenvalue)
    state = crystal.weiss().stationary(.5, [.001, -.002, .005])
    print('NH2 total moment mu_B', state.moment_mu_b, 'residual', state.residual)


if __name__ == '__main__':
    report()
