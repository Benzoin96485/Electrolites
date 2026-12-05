"""Independent energies and nuclear derivatives for the shared forward API."""
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO, LocalGradients
from electrolites.dlpno.local_blocks import BlockAdjointDLPNO


@pytest.fixture(scope='module')
def reference():
    mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57',
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged
    return mf


def driver(reference, triples):
    return LocalDLPNO(reference, pno='normal', triples=triples, verbose=0,
                      lmo_cut=1e-6, pao_cut=1e-6, E_CONVERGENCE=1e-11,
                      R_CONVERGENCE=1e-10, MAXITER=150, T_CUT_ITER=0.)


def forbidden_energy(*args, **kwargs):
    raise AssertionError('Shared forward repeated the standalone correlated energy')


@pytest.mark.parametrize('triples,level,target', [
    (None, 'mp2', 'lmp2'), (None, 'ccsd', 'ccsd'),
    ('t0', 'auto', 'corr'), ('t1', 'auto', 'corr'),
])
def test_energy_and_all_gradient_components(reference, triples, level, target, tmp_path):
    ordinary = driver(reference, triples)
    ordinary.kernel()
    expected_energy = reference.e_tot + ordinary.e[target]
    ordinary_gradient = ordinary.nuc_grad_method(level=level)
    expected_gradient = ordinary_gradient.kernel()

    fresh = driver(reference, triples)
    checkpoint = tmp_path/'response.npz' if triples == 't1' else None
    gradient = fresh.nuc_grad_method(level=level, response_checkpoint=checkpoint)
    with patch.object(LocalDLPNO, 'kernel', forbidden_energy):
        energy, actual = gradient.energy_and_gradient()

    assert abs(energy - expected_energy) < 2e-8
    assert np.max(abs(actual - expected_gradient)) < 1e-8
    assert gradient.energy_components['tot'] == energy
    assert gradient.diagnostics['shared_forward']
    assert not gradient.diagnostics['independent_energy_check']
    assert gradient.diagnostics['energy_error'] is None
    assert fresh.e == {}  # No incomplete amplitudes published as a solved energy.
    assert not gradient._shared_forward
    with pytest.raises(ValueError, match='prior correlated energy'):
        ordinary_gradient.energy_and_gradient()

    if checkpoint is not None:
        restored = LocalGradients.from_response_checkpoint(checkpoint)
        assert np.max(abs(restored.kernel(atmlst=[2, 0]) - actual[[2, 0]])) < 1e-8
        with pytest.raises(ValueError, match='fresh local DLPNO driver'):
            restored.energy_and_gradient()


def test_t1_independent_nuclear_difference(reference):
    _, gradient = driver(reference, 't1').nuc_grad_method().energy_and_gradient(atmlst=[1])
    coords = reference.mol.atom_coords()
    errors = []
    for step in (1e-3, 5e-4):
        energies = []
        for sign in (1, -1):
            displaced = coords.copy()
            displaced[1, 2] += sign*step
            atoms = [(reference.mol.atom_symbol(i), xyz) for i, xyz in enumerate(displaced)]
            mol = gto.M(atom=atoms, unit='Bohr', basis='6-31g', verbose=0)
            mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
            assert mf.converged
            energies.append(driver(mf, 't1').kernel())
        numerical = (energies[0] - energies[1])/(2*step)
        errors.append(abs(numerical - gradient[0, 2]))
    assert max(errors) < 1e-6
    assert errors[1] < errors[0]  # Central-difference truncation decreases.


def test_shared_flag_is_reset_after_graph_failure(reference):
    gradient = driver(reference, None).nuc_grad_method(level='mp2')
    with patch.object(BlockAdjointDLPNO, 'kernel', side_effect=RuntimeError('injected graph failure')):
        with pytest.raises(RuntimeError, match='injected graph failure'):
            gradient.energy_and_gradient()
    assert not gradient._shared_forward
    assert gradient.base.e == {}
    assert gradient.energy is None
