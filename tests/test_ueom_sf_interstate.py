"""Independent determinant and basis tests of ordered SF to SF properties."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import eom_uccsd, uccsd

from electrolites import ueom_sf_density as sf
from electrolites._ueom_sf_left import SpinFlipPairs
from test_ueom_dyson import _cluster, _destroy, _exp_action
from test_ueom_sf_left import H5, configurations


def compare_interstate(mc, p, transition):
    """Form ordered matrix elements on a full Fock space without Lambda."""
    (na, va), (nb, vb) = (x.shape for x in mc.t1)
    no = na + nb
    spin = np.repeat([0, 1, 0, 1], [na, nb, va, vb])
    ops = [_destroy(i, len(spin)) for i in range(len(spin))]
    ref = np.zeros(1 << len(spin))
    ref[(1 << no)-1] = 1.
    project, _ = configurations(ops, na, nb, va, ref)
    cluster = _cluster((mc.t1, mc.t2), spin, ops[:no], ops[no:])
    bra = _exp_action(-cluster.T, project @ p.left.T, no)
    ket = _exp_action(cluster, project @ p.right.T, no)
    with mc.mol.with_common_orig(transition.origin):
        pos = mc.mol.intor_symmetric('int1e_r', comp=3)
    mask = mc.get_frozen_mask()
    mu = np.zeros((len(p.right), len(p.right), 3))
    err = 0.
    for s in range(2):
        idx = np.flatnonzero(spin == s)
        d = np.empty(mu.shape[:2]+(len(idx),)*2)
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                d[:, :, a, b] = bra.T @ (ops[j].T @ (ops[i] @ ket))
        c = mc.mo_coeff[s][:, mask[s]]
        mu -= np.einsum('ijpq,xqp->ijx', d, c.T @ pos @ c)
        for side, matrix in [('ij', d), ('ji', d.swapaxes(0, 1))]:
            expected = matrix[np.ix_(transition.initial, transition.final)]
            actual = transition.transition(side)[s]
            err = max(err, np.max(abs(expected-actual)))
            assert_allclose(expected, actual, atol=1e-11, rtol=0)
            assert_allclose(c @ expected @ c.T, transition.transition(side, ao=True)[s],
                            atol=1e-11, rtol=0)
    pick = np.ix_(transition.initial, transition.final)
    a, b = mu[pick], mu.swapaxes(0, 1)[pick]
    gap = (p.energies[None, :] - p.energies[:, None])[pick]
    expected = 2./3*gap*np.sum(a*b, axis=-1)
    assert_allclose(transition.gap, gap, atol=1e-14)
    assert_allclose(transition.mu_ij, a, atol=2e-11, rtol=0)
    assert_allclose(transition.mu_ji, b, atol=2e-11, rtol=0)
    assert_allclose(transition.f_ij, expected, atol=1e-11, rtol=0)
    assert_allclose(transition.f_ji, -expected, atol=1e-11, rtol=0)
    print('SF targets max density, moment, f errors', err, max(np.max(abs(a-transition.mu_ij)),
          np.max(abs(b-transition.mu_ji))), np.max(abs(expected-transition.f_ij)))


def test_interstate():
    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = cc.UCCSD(mf, frozen=([1, 4], [3]))
    rng = np.random.default_rng(239)
    mc.t1, mc.t2 = uccsd.vector_to_amplitudes(rng.normal(scale=.08, size=mc.vector_size()),
                                              mc.nmo, mc.nocc)
    obj = eom_uccsd.EOMEESpinFlip(mc)
    right = np.zeros((6, obj.vector_size()))
    direction = np.repeat([-1, 1, 1, -1, -1, 1], [4, 2, 0, 2, 4, 2])
    right[:4, direction == -1] = rng.normal(size=(4, 10))
    right[4:, direction == 1] = rng.normal(size=(2, 4))
    right /= np.linalg.norm(right, axis=1)[:, None]
    left = np.linalg.solve(right @ right.T, right)
    w = np.array([.02, .02, .11, .11, .15, .24])
    p = SpinFlipPairs(w, np.array([-1]*4+[1]*2), right, left, w,
                      np.zeros(6), np.zeros(6), ((0, 1), (2, 3), (4,), (5,)), 6)

    def run(pairs, initial=(0, 1), final=(2, 3), origin=None):
        sf._validate(mc.t1, pairs)
        selection = sf._selection(pairs, initial, final, origin)
        return sf._interstate(mc, pairs, *selection, np, obj.vector_to_amplitudes)

    a = run(p)
    compare_interstate(mc, p, a)
    compare_interstate(mc, p, run(p, 4, 5, [1., 2., -3.]))
    b = run(p, (2, 3), (0, 1), [50., -40., 7.])
    assert_allclose(b.mu_ij, a.mu_ji.swapaxes(0, 1), atol=1e-12)
    assert_allclose(b.f_ij, -a.f_ij.T, atol=1e-12)
    # Independent nonorthogonal changes in the two degenerate manifolds.
    u = np.eye(6)
    u[:2, :2] = [[1.2, .3], [-.4, .8]]
    u[2:4, 2:4] = [[.8, -.7], [.3, 1.3]]
    q = replace(p, right=u@right, left=np.linalg.solve(u.T, left))
    rotated = run(q)
    assert not np.allclose(a.f_ij, rotated.f_ij)
    assert_allclose(a.mean_f, rotated.mean_f, atol=1e-12)
    assert_allclose(a.mean_f, a.f_ij.sum()/2, atol=1e-12)
    # Antiparallel ordered moments give negative signed line strengths.
    negative = replace(a, mu_ji=-a.mu_ij)
    assert np.all(negative.f_ij < 0.)
    for bad in [(0, 0, None), (0, 4, None), (0, [1, 1], None), (-1, 2, None),
                (True, 2, None), (0, [], None), (1, 2, [1., 2., np.nan])]:
        with pytest.raises(ValueError):
            sf._selection(p, *bad)
