"""Spin-flip EOM-CCSD in a full Fock space, independent of device code."""
from itertools import combinations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import cc, gto, lib, scf
from pyscf.cc import eom_uccsd, uccsd

from electrolites import _ueom_sf_left as sf
from test_ueom_dyson import _cluster, _destroy, _exp_action, _hamiltonian


H5 = 'H 0 0 0; H 0 .1 .70; H .2 .1 2; H 0 0 2.8; H .5 1.5 1'


def configurations(ops, na, nb, va, ref):
    """Fermion strings in packed order, without the PySCF unpacker."""
    i, j, a, b = np.split(np.arange(len(ops)), np.cumsum([na, nb, va]))
    columns, direction = [], []

    def single(occ, vir, delta):
        for m, e in product(occ, vir):
            columns.append(ops[e].T @ (ops[m] @ ref))
            direction.append(delta)

    def double(occupied, virtual, delta):
        for (m, n), (e, f) in product(occupied, virtual):
            columns.append(ops[e].T @ (ops[f].T @ (ops[n] @ (ops[m] @ ref))))
            direction.append(delta)

    def pairs(x):
        return ((m, n) for m in x for n in x if m > n)

    single(i, b, -1)
    single(j, a, 1)
    double(product(j, i), pairs(a), 1)
    double(pairs(i), product(b, a), -1)
    double(product(i, j), pairs(b), -1)
    double(pairs(j), product(a, b), 1)
    return np.column_stack(columns), np.array(direction)


def fitted_hamiltonian(mc, eris, coeff, spins, ops):
    """Use the SCF Fock matrix and the fitted fluctuation potential."""
    aux = lib.unpack_tril(np.vstack(list(mc.with_df.loop())))
    pairs = coeff.T @ aux @ coeff
    pairs[:, spins[:, None] != spins] = 0.
    v = np.einsum('Ppq,Prs->pqrs', pairs, pairs)
    h = np.zeros(v.shape[:2])
    for s, f in enumerate((eris.focka, eris.fockb)):
        h[np.ix_(spins == s, spins == s)] = f
    for i in range(sum(mc.nocc)):
        h -= v[:, :, i, i] - v[:, i, i, :]
    op = sum(h[p, q]*(ops[p].T @ ops[q]) for p, q in zip(*np.nonzero(h)))
    holes = {(i, j): ops[j] @ ops[i] for i, j in combinations(range(len(ops)), 2)}
    for (i, j), a in holes.items():
        for (k, m), b in holes.items():
            x = v[i, k, j, m] - v[i, m, j, k]
            if x:
                op += x*(a.T @ b)
    return op


@pytest.mark.parametrize('fit', [False, True])
def test_fock_space(fit):
    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = cc.UCCSD(mf)
    if fit:
        mc = mc.density_fit()
    mc.run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=150)
    assert mf.converged and mc.converged
    eris = mc.ao2mo()
    obj = eom_uccsd.EOMEESpinFlip(mc)
    h = obj.make_imds(eris)
    na, nb = mc.nocc
    no = int(na + nb)
    ca, cb = mc.mo_coeff
    coeff = np.hstack((ca[:, :na], cb[:, :nb], ca[:, na:], cb[:, nb:]))
    va, vb = ca.shape[1] - na, cb.shape[1] - nb
    spins = np.repeat([0, 1, 0, 1], [na, nb, va, vb])
    ops = [_destroy(i, len(spins)) for i in range(len(spins))]
    ref = np.zeros(1 << len(spins))
    ref[(1 << no)-1] = 1.
    p, direction = configurations(ops, na, nb, va, ref)
    for delta in (-1, 1):
        slices = sf._slices(mc.t1, delta)
        assert slices[0][1].stop == (na*vb if delta == -1 else nb*va)
        idx = np.empty(slices[-1][1].stop, dtype=int)
        for packed, part in slices:
            idx[part] = np.arange(packed.start, packed.stop)
        assert np.array_equal(idx, np.flatnonzero(direction == delta))
    eye = np.eye(obj.vector_size())
    assert_allclose(p.T @ p, eye, atol=0)
    ham = (fitted_hamiltonian(mc, eris, coeff, spins, ops) if fit else
           _hamiltonian(mf, coeff, spins, ops))
    t = _cluster((mc.t1, mc.t2), spins, ops[:no], ops[no:])
    energy = ref @ (ham @ _exp_action(t, ref, no))
    j = p.T @ _exp_action(-t, ham @ _exp_action(t, p, no), no) - energy*eye
    right = np.column_stack([obj.matvec(x, h) for x in eye])
    # Single-row ovvv slices exercise both mixed-spin slab boundaries.
    left = np.column_stack([sf.sf(obj, x, h, np.einsum, uccsd.make_tau,
                                 lambda *_: 1) for x in eye])
    print('H5 fit', fit, 'size', len(j), 'transpose', np.max(abs(left-right.T)),
          'Fock space', np.max(abs(left-j.T)))
    assert_allclose(left, right.T, rtol=0, atol=3e-12)
    assert_allclose(left, j.T, rtol=0, atol=2e-9)
    assert np.linalg.norm(j - j.T) > .01
    assert_allclose(left[direction[:, None] != direction], 0., atol=0.)


def test_nonnormal_near_degeneracy():
    # A repeated eigenvalue and a distinct, very close third root.
    w = np.array([.12, .12, .12000003, .33])
    r = np.array([[1., 0., 0., 0.], [.3, .5, 0., 0.], [.7, .2, .4, 0.],
                  [0., .5, .3, .6]])
    r /= np.linalg.norm(r, axis=1)[:, None]
    j = (r.T*w) @ np.linalg.inv(r.T)
    assert np.linalg.norm(j @ j.T - j.T @ j) > .01
    raw = np.linalg.inv(r.T)
    raw[:2] = np.array([[.6, .8], [.8, -.6]]) @ raw[:2]
    raw /= np.linalg.norm(raw, axis=1)[:, None]
    dual = sf._dual(w, r, w, raw, 1e-9)
    assert_allclose(dual @ r.T, np.eye(4), atol=1e-14)
    assert_allclose(dual @ j, w[:, None]*dual, atol=1e-14)
    assert_allclose(r @ j.T, w[:, None]*r, atol=1e-14)
    with pytest.raises(RuntimeError, match='singular'):
        sf._dual(w, r, w, raw[[0, 0, 2, 3]], 1e-9)
    # An almost defective eigenbasis. The overlap has condition number
    # one, but both singular values are too small for a reliable dual.
    with pytest.raises(RuntimeError, match='singular'):
        sf._dual(w[1:3], np.array([[1., 0.], [1., 1e-10]]),
                 w[1:3], np.array([[1e-10, -1.], [0., 1.]]), 1e-9)
    with pytest.raises(RuntimeError, match='energies'):
        sf._dual(w, r, w + 1e-4, raw, 1e-9)
    with pytest.raises(RuntimeError, match='inconsistent'):
        sf._dual(w, r, w, raw[::-1], 1e-9)
    for bad in (raw*1j, raw*np.nan):
        with pytest.raises(RuntimeError, match='finite real'):
            sf._dual(w, r, w, bad, 1e-9)


def test_transpose_away_from_cc_solution():
    """No cancellation by CC residuals, unequal alpha and beta dimensions."""
    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = cc.UCCSD(mf, frozen=([4], [])).density_fit()
    eris = mc.ao2mo()
    _, t1, mc.t2 = mc.init_amps(eris)
    rng = np.random.default_rng(324)
    mc.t1 = tuple(.03*rng.normal(size=a.shape) for a in t1)
    assert mc.nmo == (4, 5)
    obj = eom_uccsd.EOMEESpinFlip(mc)
    h = obj.make_imds(eris)
    eye = np.eye(obj.vector_size())
    j = np.column_stack([obj.matvec(x, h) for x in eye])
    for x in rng.normal(size=(4, len(eye))):
        y = sf.sf(obj, x, h, np.einsum, uccsd.make_tau, lambda *_: 1)
        assert_allclose(y, x @ j, rtol=0, atol=3e-12)
