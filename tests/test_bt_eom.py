"""Independent spin-orbital checks for neutral bt-PNO EOM-CCSD."""
from copy import copy
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import ccsd, dfccsd, eom_rccsd
import pytest
from scipy.linalg import expm

from electrolites import bt_eom as bt, cvs, local_eom as le
from electrolites.dlpno.reference_cpu import CPUDLPNO
from test_local_eom import WATER, _mf
import test_steom
from test_steom import ccsd as converged_reference
fock_space = test_steom.fock_space


def _ref(cc):
    o, v = cc.t1.shape
    mask = np.ones((o, o), bool)
    return le.BackTransformed(cc, np.eye(o), (np.eye(v),)*(o*o), mask, mask, 'zero',
                              cc.e_tot, cc.e_tot-.01)


@pytest.mark.parametrize('scale', [1., .8])
def test_ee_commutator_and_transition_operators(fock_space, scale):
    cc, a, hbar, ref = fock_space
    cc = copy(cc)
    o, v = cc.t1.shape
    n = o+v
    op = [[sum(a[2*p+s].T @ a[2*q+s] for s in (0, 1)) for q in range(n)] for p in range(n)]
    ov = np.array([[op[o+b][i] for b in range(v)] for i in range(o)])

    def operator(u):
        singles, doubles = ccsd.vector_to_amplitudes(u, n, o)
        return (np.einsum('ia,iaxy->xy', singles, ov)
                + .5*np.einsum('ijab,iaxy,jbyz->xz', doubles, ov, ov, optimize=True))

    t = operator(cc.amplitudes_to_vector(cc.t1, cc.t2))
    hbar = expm((1-scale)*t) @ hbar @ expm((scale-1)*t)
    t *= scale
    cc.t1, cc.t2 = scale*cc.t1, scale*cc.t2
    cc.converged = False
    cc.e_corr = cc.energy(cc.t1, cc.t2)
    model = _ref(cc)
    assert abs(model.e_reference - (ref @ hbar @ ref + cc.mol.energy_nuc())) < 1e-10

    basis = np.eye(cc.vector_size())
    operators = np.array([operator(u) for u in basis])
    b = (operators @ ref).T
    metric = b.T @ b
    jac = b.T @ (hbar @ b - (operators @ (hbar @ ref)).T)
    assert_allclose(metric, cvs._singlet_dual(basis, o, v), atol=1e-13)
    y = bt.kernel(model, 3, properties='fixed_t', tol=1e-10)
    x = y.absorption
    if scale < 1.:
        assert x.singles_residual > 1e-5
        assert np.max(abs(jac-b.T @ hbar @ b + metric*(ref @ hbar @ ref))) > 1e-5
    assert_allclose(jac @ y.right.T, metric @ y.right.T*y.energies, atol=1e-10)
    assert_allclose(x.left @ jac, y.energies[:, None]*(x.left @ metric), atol=1e-10)
    assert_allclose(x.left @ metric @ y.right.T, np.eye(3), atol=1e-9)
    assert_allclose(x.lam @ jac, -(ref @ hbar @ b), atol=1e-10)
    one = np.sum((y.right @ b.T)[:, np.flatnonzero(np.any(ov @ ref, axis=(0, 1)))]**2, axis=1)
    assert_allclose(y.singles_weight, one/np.sum((y.right @ b.T)**2, axis=1), atol=1e-11)

    l0, lk = (ref + b @ x.lam) @ expm(-t), (x.left @ b.T) @ expm(-t)
    r0, rk = expm(t) @ ref, expm(t) @ (ref[:, None]*x.r0 + b @ y.right.T)
    assert_allclose(l0 @ rk, 0., atol=1e-12)
    for p, q in np.ndindex(n, n):
        assert_allclose(x.dm_0k[:, p, q], l0 @ op[q][p] @ rk, atol=1e-10)
        assert_allclose(x.dm_k0[:, p, q], lk @ op[q][p] @ r0, atol=1e-10)

    # All spin components of singles and doubles, without spin adaptation.
    h, p = range(2*o), range(2*o, 2*n)
    ops = [a[m].T @ a[i] for i in h for m in p]
    ops += [a[m].T @ a[k].T @ a[j] @ a[i] for i, j in combinations(h, 2)
            for m, k in combinations(p, 2)]
    spin_b = (np.asarray(ops) @ ref).T
    mat = spin_b.T @ (hbar @ spin_b - (np.asarray(ops) @ (hbar @ ref)).T)
    all_e = np.linalg.eigvals(mat)
    triplets = bt.kernel(model, 3, triplet=True)
    for w in triplets.energies:
        assert np.count_nonzero(abs(all_e-w) < 1e-10) == 3
    for w in y.energies:
        assert np.count_nonzero(abs(all_e-w) < 1e-10) == 1


def test_nonstationary_adjoint():
    cc = converged_reference('O 0 0 0; H .01 -.757 .587; H 0 .757 .587', 'sto-3g')
    cc.t1 *= .8
    cc.t2 *= .8
    cc.converged = False
    o, v = cc.t1.shape
    eom = eom_rccsd.EOMEESinglet(cc)
    basis = np.eye(eom.vector_size())
    eris = cc.ao2mo()
    h = eom.make_imds(eris)
    right = np.asarray(eom.gen_matvec(h, eom_rccsd.eeccsd_diag(eom, h)[0])[0](basis))
    metric = cvs._singlet_dual(basis, o, v)
    adj, _, z = bt._left_cpu(cc, eris)
    delta = metric @ right.T - adj(basis) @ metric
    assert np.max(abs(delta)) < 1e-11
    d = eris.mo_energy[:o, None] - eris.mo_energy[None, o:]
    r = d*(cc.update_amps(cc.t1, cc.t2, eris)[0]-cc.t1)
    assert_allclose(np.linalg.norm(r), z, atol=1e-13)
    # The disconnected R1 Z1 terms restore the conventional ground-Lambda
    # action, exposing its mismatch with the connected EOM right action.
    corr = np.zeros_like(basis)
    for k, e in enumerate(np.eye(o*v)):
        x = np.einsum('ia,jb->ijab', e.reshape(o, v), r)
        corr[k] = cc.amplitudes_to_vector(np.zeros_like(r), x+x.transpose(1, 0, 3, 2))
    assert abs(np.max(abs(delta - metric @ corr.T)) - .0001945981) < 1e-8


def test_ee_dlpno_limit_and_truncation():
    mf = _mf(WATER, '6-31g')
    cc = dfccsd.DFCCSD(mf, frozen=1)
    cc.with_df.auxbasis = 'def2-svp-ri'
    cc.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    for cut in (0., 1e-4):
        d = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri',
                      ORCA_COMPAT=True, T_CUT_PNO=cut, T_CUT_DO=0., T_CUT_MKN=0.,
                      T_CUT_DO_IJ=0., T_CUT_DO_UV=0., T_CUT_DO_PRE=0., T_CUT_PAIRS=0.,
                      F_CUT=0., T_CUT_CLMO=0., T_CUT_CPAO=0.,
                      E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10)
        d.kernel()
        ref = le.back_transform(d)
        for triplet in (False, True):
            y = bt.kernel(ref, 2, triplet=triplet, properties=False if triplet else 'fixed_t')
            assert np.max(y.residuals) <= 1e-8
            assert np.all((y.singles_weight > .8) & (y.singles_weight <= 1.))
            assert_allclose(y.total_energies-y.energies, ref.e_reference, atol=1e-13, rtol=0)
            if not cut:
                eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(cc)
                eom.conv_tol = 1e-13
                # PySCF 2.13 skips the second singlet with two guesses.
                # test_local_ee_pair.test_dfccsd_limit independently checks
                # these two roots against explicit matrix diagonalization.
                assert_allclose(y.energies, eom.kernel(3)[0][:2], atol=1e-7, rtol=0)
            if not triplet:
                x = y.absorption
                assert np.max(x.left_residual) < 1e-8
                assert np.max(abs(x.dm_0k.trace(axis1=1, axis2=2))) < 1e-10
                assert x.lambda_residual < 1e-9
                if cut:
                    assert x.singles_residual > 1e-5
                else:
                    cc.solve_lambda()
                    assert_allclose(x.lam, cc.amplitudes_to_vector(cc.l1, cc.l2), atol=1e-7)
    with pytest.raises(TypeError, match='back_transform'):
        bt.kernel(cc)
    with pytest.raises(ValueError, match='fixed_t'):
        bt.kernel(ref, properties=True)
    with pytest.raises(ValueError, match='singlet'):
        bt.kernel(ref, triplet=True, properties='fixed_t')
