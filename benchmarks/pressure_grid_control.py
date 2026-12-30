"""Separate an independent CPKS grid from the SCF quadrature on GPU4PySCF.

python -m benchmarks.pressure_grid_control
python -m benchmarks.pressure_grid_control --cpu
"""
import argparse

import numpy as np
from pyscf import dft, gto, lib

from benchmarks.pressure_shift import ATOMS
from electrolites._population import host
from electrolites.pressure import GPA, attach


def run(spin, gpu, axis, step=0.):
    mol = gto.M(atom=ATOMS[spin], spin=spin, basis='6-31g', verbose=0)
    if step:
        coords = mol.atom_coords()
        coords[0, axis] += step
        mol.set_geom_(coords, unit='Bohr')
    mf = dft.KS(mol, xc='pbe0' if spin else 'pbe')
    mf.grids.atom_grid, mf.grids.prune = (30, 110), None
    mf.small_rho_cutoff = 0.
    if gpu:
        mf = mf.to_gpu()
    mf = attach(mf, pv=10., lebedev_order=11)
    mf.conv_tol, mf.conv_tol_grad = (1.e-12, 2.e-9) if gpu else (1.e-13, 3.e-10)
    mf.conv_tol_cpscf = 1.e-10
    mf.max_cycle = 160
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def explicit(cpu, gpu):
    """Compare the electronic partial Hessian and Fock derivative on the same MOs."""
    def parts(mf):
        obj = mf.undo_pressure().Hessian().set(grid_response=False)
        return host(obj.partial_hess_elec()), obj.make_h1(mf.mo_coeff, mf.mo_occ)

    x, f = parts(cpu)
    y, g = parts(gpu)
    print('fixed-grid partial max difference', abs(x-y).max())

    def blocks(a):
        return a if cpu.mol.spin else (a,)

    errors = []
    for c, w, a, b in zip(blocks(cpu.mo_coeff), blocks(cpu.mo_occ), blocks(f), blocks(g)):
        errors.append(abs(c.T @ np.asarray(a) @ c[:, w > 0]-host(b)).max())
    print('fixed-grid first Fock maximum differences', *errors)


def compare(spin, cpu_only=False):
    axis, target = (0, 0) if spin else (2, 2)
    component = (0, target, axis, axis)
    print('UKS PBE0 NH2 N-xx' if spin else 'RKS PBE water O-z/H2-z')
    cpu = run(spin, False, axis)
    reference = cpu.Hessian().kernel()
    print('CPU pressure driver', reference[component])
    if not cpu_only:
        import cupy as cp
        gpu = run(spin, True, axis)
        gpu.mo_coeff, gpu.mo_occ, gpu.mo_energy = map(
            cp.asarray, (cpu.mo_coeff, cpu.mo_occ, cpu.mo_energy))
        explicit(cpu, gpu)
        pv = 10.*GPA*cpu.with_pressure.volume_hessian()
        bare = gpu.undo_pressure()
        for grid in (bare.cphf_grids, bare.grids):
            with lib.temporary_env(bare, cphf_grids=grid):
                native = host(bare.Hessian().set(grid_response=True).kernel())+pv
                print('GPU native + pV', grid.atom_grid, native[component],
                      'max difference', abs(native-reference).max())
        h = gpu.Hessian().kernel()
        print('GPU pressure driver', h[component], 'max difference', abs(h-reference).max())

    def gradient(t):
        mf = run(spin, not cpu_only, axis, t)
        # The bare vacuum gradient has no dependence on a CPKS grid.
        g = mf.undo_pressure().nuc_grad_method()
        g.grid_response = True
        return host(g.kernel())+10.*GPA*mf.with_pressure.surface.volume_gradient()

    for step in (.002, .001):
        fd = (gradient(step)-gradient(-step))/(2.*step)
        print('gradient FD', step, fd[target, axis], 'column error vs CPU',
              abs(fd-reference[0, :, axis]).max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true', help='only run CPU Hessians and slopes')
    args = parser.parse_args()
    for spin in (1, 0):
        compare(spin, args.cpu)
