"""GPU regressions for adaptive molecular SCF. Run as a standalone script."""
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import cupy as cp
import numpy as np
from pyscf import gto
from gpu4pyscf import dft
from gpu4pyscf.scf import hf

import electrolites

electrolites.patch('adaptive_scf')


def test_batch_selection():
    with patch.object(electrolites, 'patch', side_effect=lambda names, **kw: names):
        with patch.dict(os.environ):
            os.environ.pop('ELECTROLITES_ADAPTIVE_SCF', None)
            assert 'adaptive_scf' not in electrolites.patch_all()
        with patch.dict(os.environ, ELECTROLITES_ADAPTIVE_SCF='0'):
            assert 'adaptive_scf' not in electrolites.patch_all()
        with patch.dict(os.environ, ELECTROLITES_ADAPTIVE_SCF='1'):
            assert 'adaptive_scf' in electrolites.patch_all()
            assert electrolites.patch_all(only=['fastxc']) == ['fastxc']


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


def test_direct_plateau():
    from electrolites.adaptive_scf import _Iterations, _Switch
    from electrolites.scf_recovery import strict_builds
    mf = SimpleNamespace(callback=None, conv_tol=1e-12, direct_scf=True)
    # A small gradient and energy increments just above tolerance should only
    # request full J/K when the backend actually accumulates direct updates.
    env = dict(mf=mf, norm_gorb=2e-9, e_tot=-10., last_hf_e=-10.+2e-10,
               conv_tol=mf.conv_tol, conv_tol_grad=1e-8,
               mo_energy=None, mo_coeff=None, mo_occ=None)
    for use_df in (False, True):
        mf.with_df = object() if use_df else None
        tracker = _Iterations(mf, 'diis', 0)
        try:
            for cycle in range(12):
                tracker(dict(env, cycle=cycle))
        except _Switch:
            assert not use_df and tracker.reason == 'energy_plateau' and tracker.count == 12
        else:
            assert use_df
    build = mf.get_veff = lambda mol, dm, dm_last, vhf_last, hermi: (dm_last, vhf_last)
    with strict_builds(mf, full_fock=True):
        assert mf.get_veff(None, 'current', 'previous', 'cached', 1) == (None, None)
    assert mf.get_veff is build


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
    from electrolites import stability
    mf = build('O 0 0 0; H 0 .76 .58; H 0 -.76 .58', spin=1, charge=1).PCM()
    mf.xc = 'wb97m-v'
    mf.nlcgrids.level = 1
    mf.with_solvent.eps = 8.0
    mf.kernel()
    assert mf.converged, mf.adaptive_scf_report
    assert mf.adaptive_scf_report['stages'][-1]['internal_stability']['includes_nlc_response']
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
    def derivative(angle):
        mf.mo_coeff = orbitals(angle)
        fock = stability._fock_mo(mf)
        return 2 * float(mf.mo_coeff[1, :, j] @ fock[1] @ mf.mo_coeff[1, :, i])
    center, step = 0.19, 1e-4
    finite_difference = (energy(center+step)-energy(center-step))/(2*step)
    assert abs(derivative(center)-finite_difference) < 1e-6

    # Probe the actual internal Hessian product against the derivative of the
    # full VV10 + PCM gradient along the same beta occupied-virtual rotation.
    curvature = (derivative(step)-derivative(-step))/(2*step)
    mf.mo_coeff = original
    na = mf.nelec[0]
    idx = na*(original.shape[-1]-na) + i
    diagonal = []
    def probe(hop, hdiag, *args, **kwargs):
        direction = cp.zeros((1, hdiag.size))
        direction[0, idx] = 1.
        diagonal.append(float(hop(direction)[0, idx]))
        return np.array([1.]), direction
    with patch.object(stability, '_davidson', probe):
        mf.stability(nroots=1, internal_with_nlc=True)
        mf.stability(nroots=1, internal_with_nlc=False)
    assert abs(diagonal[0]-curvature) < 2e-6, (diagonal, curvature)
    assert abs(diagonal[0]-diagonal[1]) > 2e-6, (diagonal, curvature)


if __name__ == '__main__':
    test_batch_selection()
    test_relative_diis()
    test_direct_plateau()
    test_control()
    test_budget()
    test_uks_instability()
    test_pcm_fock()
    print('adaptive SCF controls, cycle budget, spin instability and VV10 + PCM derivatives passed')
