"""GPU regressions for adaptive molecular SCF. Run as a standalone script."""
import math

import cupy as cp
import numpy as np
from pyscf import gto
from gpu4pyscf import dft
from gpu4pyscf.scf import hf

import electrolites

electrolites.patch('adaptive_scf')


def build(atom, spin=0, charge=0):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, charge=charge, verbose=0)
    mf = dft.UKS(mol, xc='pbe') if spin else dft.RKS(mol, xc='pbe')
    mf.grids.level = 1
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-7
    return mf


def test_control():
    geometry = 'O 0 0 0; H 0 .76 .58; H 0 -.76 .58'
    native_energy = hf.scf(build(geometry))
    mf = build(geometry)
    cycles = []
    callback = mf.callback = lambda env: cycles.append(env['cycle'])
    energy = mf.kernel()
    assert mf.converged and abs(energy-native_energy) < 1e-9
    assert cycles == list(range(mf.cycles))
    assert mf.callback is callback
    assert mf.adaptive_scf_report['stages'][-1]['audit']['gradient_norm'] <= mf.conv_tol_grad
    assert mf.adaptive_scf_report['stages'][-1]['internal_stability']['converged']
    # A warm, single-cycle call and a non-iterative call keep the usual interface.
    assert abs(mf.kernel(dm0=mf.make_rdm1())-energy) < 1e-9
    mf.max_cycle = 0
    assert abs(mf.kernel()-energy) < 1e-9
    assert mf.adaptive_scf_report['status'] == 'bypassed'


def test_relative_diis():
    from electrolites.adaptive_scf import _RelativeCDIIS
    solver = _RelativeCDIIS()
    # Independent errors with a 1:2 norm ratio give Pulay weights 4/5, 1/5.
    gram = solver._H = np.array([[0., 1., 1.], [1., 1e-18, 0.], [1., 0., 4e-18]])
    solver.get_vec = lambda i: cp.eye(2)[i]
    assert np.allclose(solver.extrapolate(2).get(), [0.8, 0.2])
    assert solver._H is gram and gram[1, 1] == 1e-18


def test_budget():
    mf = build('O 0 0 0; H 0 .76 .58; H 0 -.76 .58')
    mf.max_cycle = 1
    mf.level_shift = 0.25
    mf.scf()
    assert not mf.converged and mf.adaptive_scf_report['status'] == 'budget_exhausted'
    assert mf.cycles == mf.max_cycle == 1 and mf.level_shift == 0.25


def test_uks_instability():
    reference = build('H 0 0 0; H 0 0 3')
    restricted_energy = reference.kernel()
    mf = dft.UKS(reference.mol, xc='pbe')
    mf.grids.level = 1
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-7
    density = reference.make_rdm1() / 2
    energy = mf.kernel(dm0=cp.stack([density, density]))
    stages = mf.adaptive_scf_report['stages']
    assert any(s['reason'] == 'internal_instability' for s in stages), stages
    assert mf.converged and energy < restricted_energy - 1e-3
    assert np.allclose(stages[-1]['audit']['electrons'], [1, 1], atol=1e-8)
    assert stages[-1]['internal_stability']['stable']


def test_pcm_fock():
    # At a displaced determinant the orbital derivative checks the sign and
    # the magnitude of the solvent potential used by the stability Hessian.
    from electrolites.stability import _fock_mo
    mf = build('O 0 0 0; H 0 .76 .58; H 0 -.76 .58', spin=1, charge=1).PCM()
    mf.with_solvent.eps = 8.0
    mf.kernel()
    assert mf.converged, mf.adaptive_scf_report
    original, occ = mf.mo_coeff.copy(), mf.mo_occ
    i, j = mf.nelec[1]-1, mf.nelec[1]
    def orbitals(angle):
        c = original.copy()
        a, b = original[1, :, i], original[1, :, j]
        c[1, :, i] = math.cos(angle)*a + math.sin(angle)*b
        c[1, :, j] = math.cos(angle)*b - math.sin(angle)*a
        return c
    def energy(angle):
        dm = mf.make_rdm1(orbitals(angle), occ)
        v = mf.get_veff(mf.mol, dm)
        return float(mf.energy_tot(dm, mf.get_hcore(), v))
    center, step = 0.19, 1e-4
    mf.mo_coeff = orbitals(center)
    fock = _fock_mo(mf)
    derivative = 2 * float(mf.mo_coeff[1, :, j] @ fock[1] @ mf.mo_coeff[1, :, i])
    finite_difference = (energy(center+step)-energy(center-step))/(2*step)
    assert abs(derivative-finite_difference) < 1e-6, (derivative, finite_difference)


if __name__ == '__main__':
    test_relative_diis()
    test_control()
    test_budget()
    test_uks_instability()
    test_pcm_fock()
    print('adaptive SCF controls, cycle budget, spin instability and PCM derivative passed')
