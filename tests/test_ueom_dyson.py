"""CPU checks of the UCCSD transpose and Dyson operators in full Fock space.

No GPU required. Run directly or with pytest. Determinants here are bit
strings of spin orbitals, never the production representation.
"""
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import ao2mo, cc, gto, scf
from pyscf.cc import addons, eom_uccsd, uccsd
from scipy import sparse

from electrolites import _ueom_left
from electrolites.ueom_dyson import _one_spin, _pair


def test_pair():
    r = np.eye(3)
    # The returned order, scale and basis in a degenerate pair can all differ.
    er = np.array([.1, .2, .2])
    el = er[[2, 0, 1]]
    left = np.array([[0., 3., 2.], [-1., 0., 0.], [0., 4., -1.]])
    assert_allclose(_pair(er, r, el, left), r, atol=1e-14)
    paired, order = _pair(er, r, el, left, return_order=True)
    assert_allclose(paired, r, atol=1e-14)
    assert_allclose(el[order], er, atol=0)
    assert_raises(RuntimeError, _pair, er, r, el + .1, left)
    assert_raises(RuntimeError, _pair, er, r, el, left[[0, 1, 0]])
    assert_raises(ValueError, _pair, er, r, el, left * 1j)
    assert_raises(ValueError, _pair, er, r, el, left * np.nan)
    assert_raises(RuntimeError, _pair, er, r, er, np.eye(3) + .1)


def _destroy(p, n):
    col = np.array([x for x in range(1 << n) if x & (1 << p)])
    phase = [(-1)**int(x & ((1 << p)-1)).bit_count() for x in col]
    return sparse.csr_matrix((phase, (col ^ (1 << p), col)), shape=(1 << n,)*2)


def _exp_action(t, v, no):
    # Each application excites at least one electron.
    out = term = v
    for k in range(1, no + 1):
        term = t @ term / k
        out = out + term
    return out


def _cluster(amps, spins, occ, vir):
    t1, t2 = (addons.spatial2spin(a, spins) for a in amps)
    op = sum(t1[i, a] * (va.T @ oi) for i, oi in enumerate(occ)
             for a, va in enumerate(vir) if t1[i, a])
    for i, j in combinations(range(len(occ)), 2):
        for a, b in combinations(range(len(vir)), 2):
            if t2[i, j, a, b]:
                op += t2[i, j, a, b] * (vir[a].T @ vir[b].T @ occ[j] @ occ[i])
    return op


def _hamiltonian(mf, coeff, spins, ops):
    h = coeff.T @ mf.get_hcore() @ coeff
    eri = ao2mo.kernel(mf.mol, coeff, compact=False).reshape((len(ops),)*4)
    same = spins[:, None] == spins
    eri *= same[:, :, None, None] * same[None, None, :, :]
    result = sum(h[p, q] * (ap.T @ aq) for p, ap in enumerate(ops)
                 for q, aq in enumerate(ops) if same[p, q])
    pairs = {(p, q): ops[q] @ ops[p] for p, q in combinations(range(len(ops)), 2)}
    for (p, q), pq in pairs.items():
        for (r, s), rs in pairs.items():
            v = eri[p, r, q, s] - eri[p, s, q, r]
            if v:
                result += v * (pq.T @ rs)
    return result


def _state(sector, obj, spins, vec, ref, occ, vir):
    r1, r2 = (obj.spatial2spin(a, spins) for a in obj.vector_to_amplitudes(vec))
    if sector == 'IP':
        out = sum(c * (op @ ref) for c, op in zip(r1, occ))
        for i, j, a in zip(*np.nonzero(r2)):
            if i < j:
                out += r2[i, j, a] * (vir[a].T @ (occ[i] @ (occ[j] @ ref)))
    else:
        out = sum(c * (op.T @ ref) for c, op in zip(r1, vir))
        for i, a, b in zip(*np.nonzero(r2)):
            if a < b:
                out += r2[i, a, b] * (vir[a].T @ (vir[b].T @ (occ[i] @ ref)))
    return out


def _compare_operators(mc, sector, spins, ref, occ, vir, h, t, lam):
    obj = getattr(eom_uccsd, 'EOM' + sector)(mc)
    imds = obj.make_imds(mc.ao2mo())
    eye = np.eye(obj.vector_size())
    right = np.column_stack([obj.matvec(v, imds) for v in eye])
    if sector == 'IP':
        left = np.column_stack([_ueom_left.ip(obj, v, imds, np.einsum) for v in eye])
    else:
        left = np.column_stack([_ueom_left.ea(obj, v, imds, np.einsum,
                                              eom_uccsd._add_vvvv_ea, uccsd.make_tau)
                                for v in eye])
    tr_err = np.max(abs(right.T - left))
    assert tr_err < 3e-12

    # Cross-check the signs and normalization of the projected determinants
    # against a direct Hamiltonian, including the 1h/2h1p or 1p/2p1h coupling.
    p = np.column_stack([_state(sector, obj, spins, x, ref, occ, vir) for x in eye])
    assert_allclose(p.T @ p, eye)
    no = len(occ)
    ket = _exp_action(t, ref, no)
    bra = _exp_action(-t.T, ref + lam @ ref, no)
    e0 = ref @ (h @ ket)
    exact = p.T @ _exp_action(-t, h @ _exp_action(t, p, no), no) - e0 * eye
    h_err = np.max(abs(exact - right))
    assert h_err < 2e-9, h_err

    # Direct matrix elements between all charged basis states and the
    # ground state. These span every possible left or right root.
    field = occ + vir
    if sector == 'EA':
        field = [x.T for x in field]
    c_ref = _exp_action(-t.T, p, no).T @ np.column_stack([op @ ket for op in field])
    g_ref = _exp_action(t, p, no).T @ np.column_stack([op @ bra for op in field])
    c, g = np.zeros_like(c_ref), np.zeros_like(g_ref)
    for i, vec in enumerate(eye):
        amp = obj.vector_to_amplitudes(vec)
        for s in (0, 1):
            c[i, spins == s], g[i, spins == s] = _one_spin(
                sector, s, mc.t1, mc.t2, mc.l1, mc.l2, amp, amp,
                np.einsum, np.concatenate)
    c_err, g_err = np.max(abs(c - c_ref)), np.max(abs(g - g_ref))
    print(sector, len(eye), 'transpose', tr_err, 'H', h_err, 'Dyson', c_err, g_err)
    assert_allclose(c, c_ref, atol=1e-12, rtol=0)
    assert_allclose(g, g_ref, atol=1e-12, rtol=0)
    return c.T @ g


def test_determinants():
    # Unequal spin dimensions, with both same-spin pairs nonempty.
    mol = gto.M(atom='H 0 0 0; H 0 .1 .70; H .2 .1 2; H 0 0 2.8; H .5 1.5 1',
                basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = cc.UCCSD(mf).run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=150)
    mc.solve_lambda()
    assert mf.converged and mc.converged and mc.converged_lambda
    na, nb = mc.nocc
    no = int(na + nb)
    ca, cb = mc.mo_coeff
    coeff = np.hstack((ca[:, :na], cb[:, :nb], ca[:, na:], cb[:, nb:]))
    spins = np.repeat([0, 1, 0, 1], [na, nb, ca.shape[1]-na, cb.shape[1]-nb])
    ops = [_destroy(i, len(spins)) for i in range(len(spins))]
    occ, vir = ops[:no], ops[no:]
    ref = np.zeros(1 << len(spins))
    ref[(1 << no)-1] = 1.
    h = _hamiltonian(mf, coeff, spins, ops)
    t = _cluster((mc.t1, mc.t2), spins, occ, vir)
    lam = _cluster((mc.l1, mc.l2), spins, occ, vir)
    ip, ea = [_compare_operators(mc, k, spins, ref, occ, vir, h, t, lam)
              for k in ('IP', 'EA')]
    assert_allclose(ip + ea.T, np.eye(len(spins)), atol=1e-12)


if __name__ == '__main__':
    test_pair()
    test_determinants()
    print('all passed')
