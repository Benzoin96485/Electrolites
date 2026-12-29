"""CCSD(2) commutator and adjoint controls independent of the GPU solver."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import ao2mo, cc, df, gto, scf
from pyscf.cc import dfccsd, eom_rccsd
from scipy import sparse

from electrolites import _eom_ccsd2_left as paired
from electrolites import bt_eom, cvs


SECTORS = {'IP': eom_rccsd.EOMIP, 'EA': eom_rccsd.EOMEA, 'EE': eom_rccsd.EOMEESinglet}
AUX = 'cc-pvdz-ri'


def hydrogen():
    mol = gto.M(atom='H 0 0 0; H 0 .1 1.5; H .3 1.7 .2; H 1.4 2.1 1.6',
                unit='Bohr', basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)


def reference(mf, fitted, frozen=None):
    ref = (dfccsd.RCCSD if fitted else cc.CCSD)(mf, frozen=frozen)
    if fitted:
        ref.with_df = df.DF(mf.mol, auxbasis=AUX)
    eris = ref.ao2mo()
    ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
    ref.t1[:] = 0.
    return ref, eris


def explicit_h4(mf, fitted):
    """Build [exp(-T2) H exp(T2), R] in the 256-dimensional Fock space.

    All annihilation signs follow from the occupied lower bits. No EOM,
    CC amplitude, or PySCF spin-conversion routine enters this calculation.
    """
    mo = mf.mo_coeff
    n, o, v = 4, 2, 2
    if fitted:
        # Keep the same exact RHF Fock matrix with fitted residual ERIs.
        eri = df.DF(mf.mol, auxbasis=AUX).ao2mo(mo, compact=False).reshape((n,)*4)
        h1 = (mo.T @ mf.get_fock() @ mo - 2*np.einsum('pqii->pq', eri[:, :, :o, :o])
              + np.einsum('piiq->pq', eri[:, :o, :o, :]))
    else:
        h1 = mo.T @ mf.get_hcore() @ mo
        eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mo), n)
    eps = mf.mo_energy
    t2 = np.empty((o, o, v, v))
    for i, j, a, b in np.ndindex(t2.shape):
        t2[i, j, a, b] = eri[i, a+o, j, b+o]/(eps[i] + eps[j] - eps[a+o] - eps[b+o])

    det = np.arange(1 << (2*n))
    destroy = []
    for p in range(2*n):
        col = det[((det >> p) & 1) == 1]
        sign = [(-1)**(int(k) & ((1 << p)-1)).bit_count() for k in col]
        destroy.append(sparse.csr_matrix((sign, (col ^ (1 << p), col)), shape=(len(det),)*2))
    e = {(p, q): sum(destroy[2*p+s].T @ destroy[2*q+s] for s in (0, 1))
         for p, q in product(range(n), repeat=2)}
    ref = np.zeros(len(det))
    ref[(1 << (2*o))-1] = 1.
    h = sum(h1[p, q]*e[p, q] for p, q in e)
    for p, q, r, s in np.ndindex(eri.shape):
        h += .5*eri[p, q, r, s]*(e[p, q] @ e[r, s] - float(q == r)*e[p, s])
    t = sum(.5*t2[i, j, a, b]*(e[o+a, i] @ e[o+b, j]) for i, j, a, b in np.ndindex(t2.shape))
    # No room for more than two doubles excitations in these eight spin orbitals.
    even = sparse.eye(len(det)) + .5*(t @ t)
    hbar = (even-t) @ h @ (even+t)
    g = hbar @ ref
    ecorr = ref @ (g - h @ ref)
    singles = [e[o+a, i] for i, a in np.ndindex(o, v)]
    ops = {
        'IP': [destroy[2*i] for i in range(o)]
              + [e[o+a, j] @ destroy[2*i] for i, j, a in np.ndindex(o, o, v)],
        'EA': [destroy[2*(o+a)].T for a in range(v)]
              + [destroy[2*(o+a)].T @ e[o+b, i] for i, a, b in np.ndindex(o, v, v)],
        'EE': singles + [(1. if k != partner else .5)*(singles[k] @ singles[partner])
                         for k, partner in zip(*np.tril_indices(o*v))],
    }
    jac, metric, shifted = {}, {}, {}
    for key, operators in ops.items():
        b = np.column_stack([r @ ref for r in operators])
        metric[key] = b.T @ b
        comm = hbar @ b - np.column_stack([r @ g for r in operators])
        jac[key] = np.linalg.solve(metric[key], b.T @ comm)
        shifted[key] = np.linalg.solve(metric[key], b.T @ (hbar @ b)) - np.eye(len(operators))*(ref @ g)
    return t2, ecorr, jac, metric, shifted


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
