"""CCSD(2) commutator and adjoint controls independent of the GPU solver."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.eom_ccsd2_h4 import SECTORS, explicit_h4, hydrogen, reference
from electrolites import _eom_ccsd2_left as paired
from electrolites import bt_eom, cvs


@pytest.mark.parametrize('fitted', [False, True])
def test_commutator_and_packed_metric(fitted):
    mf = hydrogen()
    t2, ecorr, matrices, metric, shifted = explicit_h4(mf, fitted)
    ref, eris = reference(mf, fitted)
    assert_allclose(ref.t2, t2, atol=1e-9, rtol=0)
    assert_allclose(ref.e_corr, ecorr, atol=1e-9, rtol=0)
    for sector, j in matrices.items():
        eom = SECTORS[sector](ref)
        imds = eom.make_imds(eris)
        eye = np.eye(len(j))
        a = np.column_stack([eom.matvec(x, imds) for x in eye])
        assert_allclose(a, j, atol=1e-9, rtol=0)
        # The MP2 reference does not solve the CCSD singles equation.
        assert np.max(abs(j-shifted[sector])) > .005
        if sector == 'EE':
            m = metric[sector]
            assert_allclose(m, cvs._singlet_dual(eye, *ref.t1.shape), atol=1e-13)
            action, _, singles = bt_eom._left_cpu(ref, eris)
            assert singles > .01
            adj = m @ action(eye).T @ np.linalg.inv(m)
        else:
            # The non-orthogonal basis metric is already accounted for by
            # the charged transpose. Multiplying it in again would be wrong.
            assert not np.allclose(metric[sector], eye)
            adj = np.column_stack([eom.l_matvec(x, imds) for x in eye])
        assert_allclose(adj, j.T, atol=1e-9, rtol=0)


def test_pair_nonorthogonal_invariant_subspaces():
    rng = np.random.default_rng(28)
    right = rng.normal(size=(3, 8))
    right /= np.linalg.norm(right, axis=1)[:, None]
    energies = np.array([.3, .3, .7])
    dual = np.linalg.solve(right @ right.T, right)
    left = np.array([[0., 0., -2.], [4., 1., 0.], [3., -1., 0.]]) @ dual
    left /= np.linalg.norm(left, axis=1)[:, None]
    matched, paired_left = paired._pair(energies, right, energies[[2, 0, 1]], left, 1e-9)
    assert_allclose(matched, energies)
    assert_allclose(paired_left, dual, atol=1e-13)
    # Width is bounded, even if consecutive levels make a chain of small gaps.
    assert paired._groups(np.array([.3, .3+8e-8, .3+1.6e-7, .7]), 1e-7) == ((0, 1), (2,), (3,))
    with pytest.raises(RuntimeError, match='singular'):
        paired._pair(energies, right, energies, left[[1, 1, 0]], 1e-9)
    with pytest.raises(RuntimeError, match='inconsistent'):
        paired._pair(energies, right, energies, left, 1e-9)
    with pytest.raises(RuntimeError, match='real'):
        paired._pair(energies, right, energies, left.astype(complex), 1e-9)
