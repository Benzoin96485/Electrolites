"""Independent determinants for both transition directions and SF states."""
from dataclasses import replace

import numpy as np
import pytest
from pyscf import cc, gto, scf
from numpy.testing import assert_allclose
from pyscf.cc import eom_uccsd, uccsd

from electrolites import ueom_sf_density as sf
from electrolites._ueom_sf_density import _Densities
from electrolites._ueom_sf_left import SpinFlipPairs
from test_ueom_dyson import _cluster, _destroy, _exp_action
from test_ueom_sf_left import H5, configurations


def direct(t, lam, right, left):
    """Independent explicit fermion strings, including the six SF blocks."""
    (na, va), (nb, vb) = (x.shape for x in t[0])
    spins = np.repeat([0, 1, 0, 1], [na, nb, va, vb])
    no = na + nb
    ops = [_destroy(i, len(spins)) for i in range(len(spins))]
    ref = np.zeros(1 << len(spins))
    ref[(1 << no)-1] = 1.
    project, direction = configurations(ops, na, nb, va, ref)
    cluster = _cluster(t, spins, ops[:no], ops[no:])
    ground = ref + _cluster(lam, spins, ops[:no], ops[no:]) @ ref
    bra = _exp_action(-cluster.T, ground, no)
    ket = _exp_action(cluster, ref, no)
    bras = _exp_action(-cluster.T, project @ left.T, no)
    kets = _exp_action(cluster, project @ right.T, no)
    assert_allclose(bras.T @ kets, np.eye(len(right)), atol=1e-10)
    assert_allclose((bra @ kets, bras.T @ ket), 0., atol=1e-12)
    n = len(spins)
    d00 = np.empty((n, n))
    d0k, dk0, dkk = np.empty((3, len(right), n, n))
    for p in range(n):
        for q in range(n):
            op = ops[q].T @ ops[p]
            d00[p, q] = bra @ (op @ ket)
            d0k[:, p, q] = (op.T @ bra) @ kets
            dk0[:, p, q] = bras.T @ (op @ ket)
            dkk[:, p, q] = np.sum(bras * (op @ kets), axis=0)
    return d00, d0k, dk0, dkk, direction


def test_determinants():
    # Dense, nonorthogonal kets and their duals in each spin sector.
    rng = np.random.default_rng(736)
    nmo, nocc = (5, 5), (3, 2)
    t, lam = (uccsd.vector_to_amplitudes(x, nmo, nocc)
              for x in rng.normal(scale=.08, size=(2, 54)))
    direction = np.repeat([-1, 1, 1, -1, -1, 1], [9, 4, 6, 18, 18, 6])
    right = np.eye(61) + .06*rng.normal(size=(61, 61))
    right[direction[:, None] != direction] = 0.
    left = np.linalg.inv(right.T)
    d00, d0k, dk0, dkk, actual = direct(t, lam, right, left)
    assert np.array_equal(actual, direction)
    assert np.linalg.norm(d0k-dk0.transpose(0, 2, 1)) > .1
    engine = _Densities(*t, *lam)
    assert_allclose(engine.ground, d00, rtol=0, atol=1e-12)
    err = np.zeros(3)
    for k, delta in enumerate(direction):
        r, x = (eom_uccsd.vector_to_amplitudes_eomsf(v[k], nmo, nocc)
                for v in (right, left))
        a, b, c = engine.pair(r, x, delta)
        for i, (out, ref) in enumerate(zip((a, b, c), (d0k[k], dk0[k], dkk[k]))):
            err[i] = max(err[i], abs(out-ref).max())
        for s, idx in enumerate(engine.idx):
            assert_allclose(c[np.ix_(idx, idx)].trace(), nocc[s]+(1-2*s)*delta, atol=1e-12)
    print('SF 1-RDM max abs errors 0k k0 kk', err)
    assert max(err) < 1e-12


def compare_direct(mc, result):
    """Compare every active entry against the many-electron matrix element."""
    p = result.pairs
    (na, va), (nb, vb) = (x.shape for x in mc.t1)
    spin = np.repeat([0, 1, 0, 1], [na, nb, va, vb])
    idx = [np.flatnonzero(spin == s) for s in (0, 1)]
    d00, d0k, dk0, dkk, _ = direct((mc.t1, mc.t2), (mc.l1, mc.l2), p.right, p.left)
    for k, delta in enumerate(p.delta_ms):
        hole = int(delta == 1)
        for direction, ref, h in [('0k', d0k, hole), ('k0', dk0, 1-hole)]:
            expected = ref[k][np.ix_(idx[1-h], idx[h])]
            assert_allclose(result.transition(k, direction), expected, atol=1e-11, rtol=0)
        for i in (0, 1):
            sub = np.ix_(idx[i], idx[i])
            assert_allclose(result.state()[i], d00[sub], atol=1e-11, rtol=0)
            assert_allclose(result.state(k)[i], dkk[k][sub], atol=1e-11, rtol=0)


def analyze(mc, result):
    overlap = mc.mol.intor_symmetric('int1e_ovlp')
    assert_allclose(result.populations().sum(axis=1), mc.mol.nelec, atol=1e-10, rtol=0)
    for k, delta in enumerate(result.pairs.delta_ms):
        ladder = result.spin_ladder(k)
        for index, direction in enumerate(('0k', 'k0')):
            block = result.transition(k, direction)
            ao = result.transition(k, direction, ao=True)
            assert_allclose(np.trace(ao @ overlap), ladder[index], atol=1e-11)
            nto = result.nto(k, direction)
            assert nto.hole_spin == ('alpha' if delta == -1 else 'beta')
            assert nto.particle_spin != nto.hole_spin
            s = nto.singular_values
            for c in (nto.hole_ao, nto.particle_ao):
                assert_allclose(c.T @ overlap @ c, np.eye(len(s)), atol=1e-10)
            target = block.T if direction == '0k' else block
            assert_allclose((nto.hole*s) @ nto.particle.T, target, atol=1e-11)
            assert_allclose((nto.hole_ao*s) @ nto.particle_ao.T,
                            ao.T if direction == '0k' else ao, atol=1e-11)
            assert_allclose(nto.weights, s*s/(s @ s), atol=1e-11)
            assert_allclose(nto.norm2, np.sum(block**2), atol=1e-11)
        assert_allclose(result.populations(k).sum(axis=1),
                        np.array(mc.mol.nelec)+[delta, -delta], atol=1e-9, rtol=0)
        for i, orbitals in enumerate(result.ndo(k)):
            change = result.difference(k)[i]
            assert_allclose(orbitals.attachment - orbitals.detachment,
                            .5*(change + change.T), atol=1e-10)
            assert_allclose(orbitals.change.sum(), (1-2*i)*delta, atol=1e-10, rtol=0)
            ao = result.difference(k, ao=True)[i]
            assert_allclose(ao, result.state(k, ao=True)[i] - result.state(ao=True)[i],
                            atol=1e-11)
            assert_allclose((orbitals.ao*orbitals.change) @ orbitals.ao.T,
                            .5*(ao+ao.T), atol=1e-10)


def test_frozen_and_gauge():
    # Unequal MO dimensions, one frozen hole and two noncontiguous frozen particles.
    mol = gto.M(atom=H5, basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = cc.UCCSD(mf, frozen=([1, 4], [3]))
    rng = np.random.default_rng(990)
    assert mc.nmo == (3, 4)
    (mc.t1, mc.t2), (mc.l1, mc.l2) = [
        uccsd.vector_to_amplitudes(x, mc.nmo, mc.nocc)
        for x in rng.normal(scale=.08, size=(2, mc.vector_size()))]
    obj = eom_uccsd.EOMEESpinFlip(mc)
    right = np.zeros((3, obj.vector_size()))
    direction = np.repeat([-1, 1, 1, -1, -1, 1], [4, 2, 0, 2, 4, 2])
    right[:2, direction == -1] = rng.normal(size=(2, 10))
    right[2, direction == 1] = rng.normal(size=4)
    right /= np.linalg.norm(right, axis=1)[:, None]
    left = np.linalg.solve(right @ right.T, right)
    w = np.array([.02, .02, .09])
    p = SpinFlipPairs(w, np.array([-1, -1, 1]), right, left, w,
                      np.zeros(3), np.zeros(3), ((0, 1), (2,)), 3)

    def run(pairs):
        sf._validate(mc.t1, pairs)
        return sf._assemble(mc, pairs, np, obj.vector_to_amplitudes)

    d = run(p)
    assert [v.shape for v in d.dm_0k] == [(4, 3), (4, 3), (3, 4)]
    compare_direct(mc, d)
    analyze(mc, d)
    # Nonorthogonal rotation of a tie, sign and normalization of another root.
    rot = np.array([[1., .25, 0.], [-.2, 1.2, 0.], [0., 0., -2.]])
    q = run(replace(p, right=rot @ right, left=np.linalg.solve(rot.T, left)))
    for g in p.groups:
        assert_allclose(q.transition_product(g), d.transition_product(g), atol=1e-12)
        assert_allclose(q.populations(g), d.populations(g), atol=1e-12)
        assert_allclose(q.state(g, ao=True), d.state(g, ao=True), atol=1e-12)
        assert_allclose(sum(np.prod(q.spin_ladder(i)) for i in g),
                        sum(np.prod(d.spin_ladder(i)) for i in g), atol=1e-12)
    assert_allclose(q.dm_0k[2], -2*d.dm_0k[2], atol=1e-12)
    assert_allclose(q.dm_k0[2], -.5*d.dm_k0[2], atol=1e-12)
    assert_allclose(q.nto(2).weights, d.nto(2).weights, atol=1e-12)
    assert_allclose(q.nto(2).norm2, 4*d.nto(2).norm2, atol=1e-12)
    dark = replace(d, dm_0k=tuple(np.zeros_like(m) for m in d.dm_0k))
    assert dark.nto(0).weights.size == 0
    for bad in (replace(p, left=left*2), replace(p, left=left*1j),
                replace(p, right=right*np.nan), replace(p, delta_ms=-p.delta_ms),
                replace(p, groups=((0, 2),)), replace(p, energies=w+.01)):
        with pytest.raises(ValueError):
            run(bad)
    for bad in (True, -1, 3):
        with pytest.raises(IndexError):
            d.nto(bad)
    with pytest.raises(ValueError, match='direction'):
        d.nto(0, 'kk')
    with pytest.raises(ValueError, match='group'):
        d.state((0,))
