"""A100 SF spin diagnostics against direct full-space spin operators."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

from benchmarks.eom_degenerate import geometry
from benchmarks.ueom_sf_spin import conventional
from electrolites import ueom_sf_spin as sf
from test_ueom_sf_spin import compare_direct

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from electrolites.dfuccsd import DFUCCSD  # noqa: E402
from test_ueom_sf_density_gpu import prepare  # noqa: E402
from test_ueom_sf_left_gpu import CH2, NH2  # noqa: E402


@pytest.mark.parametrize('method,atom,spin,frozen,delta', [
    ('UHF', NH2, 1, ([1, 6], [0]), -1),
    ('UHF', NH2, 1, ([1], [0, 5]), 1),
    ('ROHF', NH2, 1, 1, 1),
    ('UHF', CH2, 2, 1, -1),
])
def test_molecular(method, atom, spin, frozen, delta):
    mc = prepare(atom, spin, method, frozen)
    roots = sf.kernel(mc, 2, delta_ms=delta, parent=True)
    assert mc.l1 is mc.l2 is None
    mc.solve_lambda()
    assert mc.converged_lambda
    compare_direct(mc, roots)
    det, parent, matrix = conventional(mc, roots.pairs)
    assert_allclose(roots.determinant, det, atol=1e-12, rtol=0.)
    assert_allclose(roots.parent, parent, atol=2e-10, rtol=0.)
    assert_allclose(roots.matrix, matrix, atol=2e-11, rtol=0.)
    print(method, delta, 'determinant, parent, targets', det, parent, roots.spin_square)
    # Keep the externally cached Lambda intact, even a triples solution.
    mc._lambda_kind = 'ccsd(t)'
    before = mc.l1
    again = sf.from_pairs(mc, roots.pairs, parent=True)
    assert mc._lambda_kind == 'ccsd(t)' and mc.l1 is before
    assert_allclose(again.parent, parent, atol=2e-10, rtol=0.)
    assert_allclose(again.matrix, matrix, atol=2e-11, rtol=0.)


@pytest.mark.parametrize('method', ['UHF', 'ROHF'])
def test_degenerate_ch3(method):
    mol = geometry('ch3')
    mf = getattr(scf, method)(mol)
    if method == 'ROHF':
        mf = mf.density_fit(auxbasis='cc-pvdz-jkfit')
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    mc = DFUCCSD(mf, frozen=1)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    assert mf.converged and mc.converged
    for delta, count, group in ((-1, 2, (1, 2)), (1, 1, (0, 1))):
        spin = sf.kernel(mc, count, delta_ms=delta)
        p = spin.pairs
        assert group in p.groups and spin.parent is None
        # Mix the tie with a real nonorthogonal matrix. Preserve the dual.
        u = np.eye(len(p.energies))
        u[np.ix_(group, group)] = [[1.3, .34], [-.2, -.85]]
        if count == 2:
            u[0, 0] = -1.8
        q = replace(p, right=u @ p.right, left=np.linalg.solve(u.T, p.left))
        with patch.object(mc, 'solve_lambda', side_effect=AssertionError('no parent')):
            rotated = sf.from_pairs(mc, q)
        assert_allclose(rotated.group_mean, spin.group_mean, atol=1e-11, rtol=0.)
        expected = np.linalg.solve(u.T, spin.matrix @ u.T)
        assert_allclose(rotated.matrix, expected, atol=1e-11, rtol=0.)
        print('planar CH3', method, delta, p.groups, 'group means', spin.group_mean)


def test_two_electrons_and_refusals():
    mc = prepare('H 0 0 0; H 0 0 .74', 0, 'RHF', None)
    spin = sf.kernel(mc, parent=True)
    p = spin.pairs
    assert p.groups == ((0, 1),)
    assert sorted(spin.ms) == [-1., 1.]
    assert_allclose((spin.determinant, spin.parent), 0., atol=1e-12)
    assert_allclose(spin.matrix, 2*np.eye(2), atol=1e-12, rtol=0.)
    assert_allclose(spin.group_trace, [4.], atol=1e-12, rtol=0.)
    with pytest.raises(RuntimeError, match='residuals'):
        sf.from_pairs(mc, replace(p, energies=p.energies+.01,
                                  left_energies=p.left_energies+.01))
    with pytest.raises(ValueError, match='biorthogonal'):
        sf.from_pairs(mc, replace(p, left=p.left*2))
    with patch.object(mc, 'converged_lambda', False), patch.object(mc, 'solve_lambda'):
        with pytest.raises(RuntimeError, match='Lambda'):
            sf.from_pairs(mc, p, parent=True)
    with patch.object(mc, 'converged', False):
        with pytest.raises(RuntimeError, match='converge'):
            sf.from_pairs(mc, p)


def test_helium_hydride_fci():
    """All six polarized two-electron states in each direction are complete."""
    from pyscf import fci, gto
    from benchmarks.ueom_sf_density import fitted_hamiltonian

    mol = gto.M(atom='He 0 0 0; H 0 0 .78', charge=1, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    mc = DFUCCSD(mf.to_uhf())
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    assert mf.converged and mc.converged
    h, eri = fitted_hamiltonian(mf)
    solver = fci.direct_spin1.FCI(mol)
    e0, ci = solver.kernel(h, eri, mol.nao, mol.nelec)
    parent = solver.spin_square(ci, mol.nao, mol.nelec)[0]
    for delta, nelec in ((-1, (0, 2)), (1, (2, 0))):
        energies, vectors = solver.kernel(h, eri, mol.nao, nelec, nroots=6)
        diag = [solver.spin_square(v, mol.nao, nelec)[0] for v in vectors]
        result = sf.kernel(mc, 6, delta_ms=delta, parent=True)
        assert_allclose(result.pairs.energies, energies-e0, atol=2e-9, rtol=0.)
        assert_allclose(result.parent, parent, atol=2e-11, rtol=0.)
        assert_allclose(result.matrix, np.diag(diag), atol=2e-11, rtol=0.)
        print('HeH+', delta, 'maximum FCI spin error',
              np.max(abs(result.matrix-np.diag(diag))))
