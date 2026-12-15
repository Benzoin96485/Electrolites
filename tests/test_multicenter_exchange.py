"""Independent collinear product states and ORCA 7 determinant checks."""
from itertools import product

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2WAVENUMBER

from benchmarks.multicenter_exchange import run
from electrolites.exchange import fit_exchange, multicenter_exchange


def test_product_state_fit_and_global_reversal():
    # Explicit spin-1/2 matrices, with Pauli operators on distinct sites.
    sx, sy, sz = (np.array([[0, 1], [1, 0]])/2, np.array([[0, -1j], [1j, 0]])/2,
                  np.diag([.5, -.5]))
    h = np.zeros((16, 16), complex)
    bonds = [(0, 1), (0, 2), (1, 3), (2, 3)]
    couplings = [-20., -7., 35., 11.]
    for (i, j), value in zip(bonds, couplings):
        for op in (sx, sy, sz):
            v = np.array([1.])
            for k in range(4):
                v = np.kron(v, op if k in (i, j) else np.eye(2))
            h -= 2*value*v
    signs = np.array(list(product([1, -1], repeat=4)))
    energy = -200 + h.diagonal().real/HARTREE2WAVENUMBER
    fit = fit_exchange([.5]*4, -signs, energy, pairs=bonds)
    np.testing.assert_allclose(fit.couplings, couplings, atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.J, fit.J.T)
    assert fit.J[3, 0] == 0 and fit.dof == 11
    np.testing.assert_allclose(fit.fitted, energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fit.residuals, 0, atol=1e-12)


def test_unequal_spins_weights_and_shift():
    # One bond with S_A=1/2 and S_B=3/2. The splitting is 3 J.
    fit = fit_exchange([.5, 1.5], [[1, 1], [1, -1], [-1, 1]],
                       [-20., -20.006, -20.003], weights=[1, 2, 1])
    np.testing.assert_allclose(fit.couplings, [-.005*HARTREE2WAVENUMBER/3], atol=1e-9)
    np.testing.assert_allclose(fit.residuals, [0., -.001, .002], atol=1e-13)
    assert fit.dof == 1


def test_invalid_models_and_redundant_equations():
    rows = [[1, 1], [1, -1]]
    for spins in ([.2, .5], [.5, 0], [1, np.inf]):
        with pytest.raises(ValueError, match='spins'):
            fit_exchange(spins, rows, [0, 1])
    for pairs in ([], [(0, 2)], [(0, 1), (1, 0)], [(1, 1)]):
        with pytest.raises(ValueError, match='pair'):
            fit_exchange([.5]*2, rows, [0, 1], pairs=pairs)
    with pytest.raises(ValueError, match='rank'):
        fit_exchange([.5]*2, [[1, 1], [-1, -1]], [0, 1])
    with pytest.raises(ValueError, match='signs'):
        fit_exchange([.5]*2, [[1, 0], [-1, -1]], [0, 1])
    with pytest.raises(ValueError, match='weights'):
        fit_exchange([.5]*2, rows, [0, 1], weights=[1, 0])
    with pytest.raises(ValueError, match='energy'):
        fit_exchange([.5]*2, rows, [np.nan, 1])


def test_configuration_checks_and_unchanged_reference():
    mol = gto.M(atom='H 0 0 0; H 0 0 2.4', basis='def2-svp', spin=2, verbose=0)
    high = scf.UHF(mol)
    args = (high, [[0], [1]], [.5, .5])
    with pytest.raises(ValueError, match='converged'):
        multicenter_exchange(*args)
    high.run(conv_tol=1e-12)
    before = high.make_rdm1().copy()
    for centers in ([[0], [0]], [[], [0]], [[-1], [1]], [[0], [2]]):
        with pytest.raises(ValueError, match='disjoint'):
            multicenter_exchange(high, centers, [.5, .5])
    with pytest.raises(ValueError, match='rank'):
        multicenter_exchange(*args, signs=[[1, 1]])
    with pytest.raises(RuntimeError, match='lost spin'):
        multicenter_exchange(*args, min_spin=1.5)
    result = multicenter_exchange(*args, signs=[[-1, -1], [1, -1]])
    f = result.fit
    assert f.J[0, 1] == pytest.approx((f.energies[1]-f.energies[0])*HARTREE2WAVENUMBER)
    np.testing.assert_array_equal(high.make_rdm1(), before)
    assert high.mol.spin == 2 and high.converged


@pytest.mark.parametrize('name', ['h3', 'li3', 'h4'])
def test_orca_uhf_states_and_residual(name):
    result = run(name)
    errs = result['errors']
    assert errs['energy'] < 1e-8 and errs['coupling'] < .001
    assert max(errs['spin_square'], errs['population']) < 3e-6
    if name == 'h4':
        assert result['dof'] == 1
        assert result['max_residual'] == pytest.approx(2.4348163e-5, abs=1e-9)
    else:
        assert result['dof'] == 0 and result['max_residual'] < 1e-12
