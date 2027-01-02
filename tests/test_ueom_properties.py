"""CPU checks of both unsymmetrized EE transition densities in Fock space.

For each unit vector in a spin-conserving EE basis, evaluate every
one-body matrix element using creation and destruction operators.
"""
import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import uccsd, uccsd_rdm

from electrolites.ueom_properties import _densities
from test_ueom_dyson import _cluster, _destroy, _exp_action


def gamma(t1, t2, l1, l2):
    blocks = uccsd_rdm._gamma1_intermediates(None, t1, t2, l1, l2)
    return tuple(np.block([[oo, ov], [vo, vv]]) for oo, ov, vo, vv in zip(*blocks))


def direct(nmo, nocc, t, lam, right, left, pairs=None):
    """Evaluate both ordered matrix elements for arbitrary packed rows."""
    na, nb = nocc
    no = na + nb
    spin = np.repeat([0, 1, 0, 1], [na, nb, nmo[0]-na, nmo[1]-nb])
    ops = [_destroy(i, len(spin)) for i in range(len(spin))]
    ref = np.zeros(1 << len(spin))
    ref[(1 << no)-1] = 1

    def cluster(v):
        amplitudes = uccsd.vector_to_amplitudes(v, nmo, nocc)
        return _cluster(amplitudes, spin, ops[:no], ops[no:])

    T = cluster(t)
    ground = ref + cluster(lam) @ ref
    ket = _exp_action(T, ref, no)
    bra = _exp_action(-T.T, ground, no)
    rk = np.column_stack([cluster(v) @ ref for v in right])
    lk = np.column_stack([cluster(v) @ ref for v in left])
    r0 = -(ground @ rk)
    ket_k = _exp_action(T, rk + ref[:, None]*r0, no)
    bra_k = _exp_action(-T.T, lk, no)
    assert_allclose(bra @ ket_k, 0, atol=2e-13)
    assert_allclose(bra_k.T @ ket, 0, atol=2e-13)

    if pairs is not None:
        # Use the fluctuation operator, as in the analytical formula.
        # The reference bra here has no Lambda de-excitations. Compute
        # each term in Fock space, including the residual overlap.
        ref_bra = _exp_action(-T.T, ref, no)
        overlap = bra_k.T @ ket_k
        assert_allclose(overlap, left @ right.T, atol=2.e-13)

    # [p,q] denotes q^+ p. Keep both off-diagonal blocks.
    forward, reverse = [], []
    for s in (0, 1):
        idx = np.flatnonzero(spin == s)
        shape = (len(right) if pairs is None else len(pairs[0]), len(idx), len(idx))
        g, h = np.empty(shape), np.empty(shape)
        for i, p in enumerate(idx):
            for j, q in enumerate(idx):
                op = ops[q].T @ ops[p]
                if pairs is None:
                    g[:, i, j] = (op.T @ bra) @ ket_k
                    h[:, i, j] = bra_k.T @ (op @ ket)
                else:
                    u, v = pairs
                    elements = bra_k.T @ (op @ ket_k) - overlap * (ref_bra @ (op @ ket))
                    g[:, i, j] = elements[u, v]
                    h[:, i, j] = elements[v, u]
        forward.append(g)
        reverse.append(h)
    return r0, forward, reverse


def test_every_transition():
    nmo, nocc = (5, 5), (3, 2)
    # Both same-spin pair sectors and mixed pairs are populated. Random
    # amplitudes test the identities independently of the ground equations.
    rng = np.random.default_rng(904)
    size = 54
    t, lam = rng.normal(scale=.08, size=(2, size))
    basis = np.eye(size)
    r0, g, h = direct(nmo, nocc, t, lam, basis, basis)
    assert_allclose(r0, -lam, atol=1e-14)
    t1, t2 = uccsd.vector_to_amplitudes(t, nmo, nocc)
    l1, l2 = uccsd.vector_to_amplitudes(lam, nmo, nocc)
    err = np.zeros(2)
    for k, v in enumerate(basis):
        a, b = uccsd.vector_to_amplitudes(v, nmo, nocc)
        d, e = _densities(t1, t2, l1, l2, a, b, a, b, r0[k], gamma, np.einsum)
        for s in (0, 1):
            err[0] = max(err[0], abs(g[s][k] - d[s]).max())
            err[1] = max(err[1], abs(h[s][k] - e[s]).max())
    print('EE basis', size, 'max errors', err)
    assert err.max() < 1e-12


if __name__ == '__main__':
    test_every_transition()
    print('all passed')
