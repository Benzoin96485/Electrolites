"""Reoptimize valence densities for two MINIX cores and metal fragments."""
import numpy as np
from pyscf import gto, scf

from electrolites import displacement_motion as motion
from electrolites import eda_displacement as cd

from .eda_motion import case
from .eda_motion import check as stages
from .eda_motion import solve
from .eda_subspace_motion import check as groups
from .spinor_hessian import _diff
from .spinor_raman import maximum


def xenon(core, *, gpu=False, step=.0003):
    """Displace a single F and compare to full low-side occupations and dipole."""
    from electrolites.composite_3c import basis_3c

    basis, ecp = basis_3c(['Xe', 'F'], 'HF-3c', minix_ecp=core)
    m = gto.M(atom='Xe 0 0 0; F 0 0 1.98; F 0 0 -1.98', basis=basis, ecp=ecp,
              verbose=0, parse_arg=False)
    xyz = m.atom_coords()
    v = np.zeros_like(xyz)
    v[1, 2] = 1.
    z = np.linspace(-5., 5., 17)
    n = np.array([0., 0., 1.])

    def solve(mol, device=False):
        mf = scf.RHF(mol)
        if device:
            mf = mf.to_gpu()
        mf.max_cycle = 200
        if not device:
            mf.conv_check = False
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9 if device else 2.e-12)
        if not mf.converged:
            raise RuntimeError('unconverged XeF2 reference')
        return mf

    mf = solve(m, gpu)
    r = motion.kernel(mf, z, v, origin=np.zeros(3), axis=n)

    def sample(t):
        mol = m.set_geom_(xyz+t*v, unit='Bohr', inplace=False)
        other = solve(mol)
        f = cd.project(mol, other.make_rdm1(), z, origin=np.zeros(3), axis=n)
        return f.charge, f.density, other.dip_moment(unit='AU', verbose=0)[2]

    fd = _diff(sample, step)
    return dict(electrons=abs(float(r.reference.electrons)-m.nelectron),
                number_rate=maximum(r.derivative.electrons),
                charge=maximum(r.derivative.charge[0]-fd[0]),
                density=maximum(r.derivative.density[0]-fd[1]),
                dipole=maximum(r.dipole[0]-fd[2]))


def group_step(label):
    # Ag has a gap below .002 between two adjacent transfer numbers.
    return .00065 if label == 'ag' else .002


def direct(label):
    """Compare direct CPU and GPU kernels without a density fit."""
    from electrolites import eda_boundary_motion

    m, fragments, options = case(label)
    v = np.zeros((m.natm, 3))
    v[1:, 2] = 1.

    def values(gpu):
        mf, data = solve(m, fragments, True, options, gpu=gpu)
        r = eda_boundary_motion.kernel(mf, data, (0, 1), v, max_groups=3)
        cols = [r.distance_derivative, r.density_derivative]
        for p in (r.deformation, r.pauli, r.orbital, *(g.profile for g in r.groups)):
            cols.extend((p.derivative.charge, p.derivative.density, p.dipole))
        return np.concatenate([x.ravel() for x in cols])

    return maximum(values(False)-values(True))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct-gpu', action='store_true')
    opt = parser.parse_args()
    if opt.direct_gpu:
        for label in ('ag', 'au'):
            print('direct', label, direct(label), flush=True)
        return
    for core in ('orca7', 'def2'):
        print('XeF2', core, xenon(core), flush=True)
    for name, functional in [('au', None), ('ag', None), ('nah', None),
                             ('na2', None), ('nah', 'pbe')]:
        for cp in (False, True):
            print(name, cp, functional, flush=True)
            print('stages', stages(name, cp, xc=functional, step=.002)[0])
            errors, r = groups(name, cp, limit=3, xc=functional, step=group_step(name))
            print('crossings', r.distances, r.distance_derivative[0], r.slope)
            print([(g.channel, g.indices) for g in r.groups], errors, flush=True)


if __name__ == '__main__':
    main()
