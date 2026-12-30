"""Optional SU(2) block2 solver against independent, spin-pure PySCF roots."""
from importlib.util import find_spec

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import ao2mo, fci, gto, mcscf, scf

from electrolites.dmrg import DMRGCI, MPS, _products, fiedler_order

requires_block2 = pytest.mark.skipif(find_spec('pyblock2') is None,
                                     reason='optional block2 package not installed')


def _reference(n, spin, nroots):
    atom = [('H', (.1*(-1)**i, .2*(i % 2), i*(1.+.01*i))) for i in range(n)]
    mol = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    mc = mcscf.CASCI(mf, n, n)
    if not spin:
        mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.nroots = nroots
    mc.kernel()
    assert mc.converged
    return mc


@requires_block2
@pytest.mark.parametrize('n,spin,nroots', [(2, 0, 2), (3, 1, 2), (4, 2, 1)])
def test_casci_roots_and_transitions(n, spin, nroots, tmp_path):
    exact = _reference(n, spin, nroots)
    mc = mcscf.CASCI(exact._scf, n, n)
    solver = mc.fcisolver = DMRGCI(mc.mol, nroots=nroots, bond_dim=32,
                                   max_memory=384, scratch=tmp_path)
    mc.kernel()
    assert mc.converged and solver.converged
    assert_allclose(mc.e_tot, exact.e_tot, rtol=0, atol=1e-10)
    states = [mc.ci] if nroots == 1 else mc.ci
    controls = [exact.ci] if nroots == 1 else exact.ci
    ne = mc.nelecas
    for i, a in enumerate(states):
        assert isinstance(a, MPS) and a.root == i and a.converged
        assert_allclose(solver.spin_square(a, n, ne),
                        (spin*(spin+2)/4, spin+1), atol=1e-11, rtol=0)
        for j, b in enumerate(states):
            ci, cj = controls[i], controls[j]
            one, two = fci.direct_spin1.trans_rdm12(ci, cj, n, ne)
            da, db = fci.direct_spin1.trans_rdm1s(ci, cj, n, ne)
            d1, d2 = solver.trans_rdm12(a, b, n, ne)
            phase = np.sign(np.vdot(d2, two))
            assert phase != 0
            assert_allclose(d1, phase*one, atol=1e-9, rtol=0)
            assert_allclose(d2, phase*two, atol=1e-9, rtol=0)
            assert_allclose(solver.trans_rdm1s(a, b, n, ne),
                            phase*np.array([da, db]), atol=1e-9, rtol=0)
            raw = fci.direct_spin1.trans_rdm12(ci, cj, n, ne, reorder=False)[1]
            assert_allclose(solver.trans_rdm12(a, b, n, ne, reorder=False)[1],
                            phase*raw, atol=1e-9, rtol=0)


def test_unitary_generator_products():
    n, ne = 4, (2, 2)
    v = np.random.default_rng(36).normal(size=(6, 6))
    v /= np.linalg.norm(v)
    dm = fci.direct_spin1.make_rdm1234(v, n, ne)
    raw = fci.direct_spin1.make_rdm1234(v, n, ne, reorder=False)
    _products(dm)
    for actual, ref in zip(dm, raw):
        assert_allclose(actual, ref, atol=2e-12, rtol=0)


def test_parameter_validation_precedes_driver():
    h = np.eye(4)
    g = np.zeros((4,)*4)
    for args, exception in [
            (dict(spin=1), ValueError), (dict(nroots=21), ValueError),
            (dict(weights=[0]), ValueError), (dict(max_memory=2), MemoryError),
            (dict(noises=[.1]), ValueError), (dict(max_cycle=3), ValueError)]:
        with pytest.raises(exception):
            DMRGCI(**args).kernel(h, g, 4, 4)
    with pytest.raises(ValueError, match='symmetric'):
        DMRGCI().kernel(h, np.arange(256.).reshape((4,)*4), 4, 4)
    with pytest.raises(NotImplementedError, match='real'):
        DMRGCI().kernel(h.astype(complex), g, 4, 4)
    with pytest.raises(NotImplementedError, match='C1'):
        DMRGCI().kernel(h, g, 4, 4, wfnsym=1)

def _excitations(n, ne):
    """Direct determinant construction of every E_pq on the alpha/beta product."""
    blocks = []
    for k in ne:
        links = fci.cistring.gen_linkstr_index(range(n), k)
        t = np.zeros((n, n, len(links), len(links)))
        for src, row in enumerate(links):
            for p, q, dst, sign in row:
                t[p, q, dst, src] = sign
        blocks.append(t)
    a, b = blocks
    return (np.kron(a, np.eye(b.shape[-1])) +
            np.kron(np.eye(a.shape[-1]), b)).reshape(n*n, a.shape[-1]*b.shape[-1], -1)


def _products_on_determinants(a, b, generators, n):
    left = a.ravel() @ generators
    right = generators @ b.ravel()
    ll = np.einsum('pi,qij->pqj', left, generators).reshape(n**4, -1)
    rr = np.einsum('pij,qj->pqi', generators, right).reshape(n**4, -1)
    return ((left @ b.ravel()).reshape(n, n).T, (left @ right.T).reshape((n,)*4),
            (ll @ right.T).reshape((n,)*6), (ll @ rr.T).reshape((n,)*8))


@requires_block2
def test_four_body_state_and_transition_densities(tmp_path):
    n = 4
    mc = _reference(n, 0, 2)
    h, e = mc.get_h1eff()
    solver = DMRGCI(mc.mol, nroots=2, bond_dim=32, max_memory=384, scratch=tmp_path)
    ne = mc.nelecas
    values, (a, b) = solver.kernel(h, mc.get_h2eff(), n, ne, ecore=e)
    assert_allclose(values, mc.e_tot, rtol=0, atol=1e-10)
    generators = _excitations(n, ne)
    for j in (0, 1):
        raw = _products_on_determinants(mc.ci[0], mc.ci[j], generators, n)
        ref = fci.rdm.reorder_dm1234(*raw, inplace=False)
        dm = (solver.make_rdm1234(a, n, ne) if j == 0
              else solver.trans_rdm1234(a, b, n, ne))
        phase = np.sign(np.vdot(dm[1], ref[1]))
        assert phase != 0
        for x, y in zip(dm, ref):
            assert_allclose(x, phase*y, rtol=0, atol=2e-9)
        _products(dm)
        for x, y in zip(dm, raw):
            assert_allclose(x, phase*y, rtol=0, atol=2e-9)
    solver.max_memory = 1
    with pytest.raises(MemoryError, match='4-RDM'):
        solver.trans_rdm1234(a, b, n, ne)

@requires_block2
def test_root_tracking_and_restart(tmp_path):
    from dataclasses import replace

    mc = _reference(4, 0, 2)
    ne = mc.nelecas
    h, e = mc.get_h1eff()
    g = mc.get_h2eff()
    solver = DMRGCI(mc.mol, nroots=2, weights=[.65, .35], bond_dim=[16, 32],
                    davidson_tol=1e-20, max_memory=384, scratch=tmp_path)
    _, old = solver.kernel(h, g, 4, ne, ecore=e)
    assert not solver.history.restarted
    change = np.zeros_like(h)
    change[0, 1] = change[1, 0] = .001
    _, new = solver.kernel(h + change, g, 4, ne, ci0=old, ecore=e)
    assert solver.history.restarted
    ref, vec = mc.fcisolver.kernel(h + change, g, 4, ne, ecore=e)
    assert_allclose(solver.e_tot, ref, atol=1e-10, rtol=0)
    permuted = [replace(new[1], phase=-1), new[0]]
    tracking = solver.match_roots(old, permuted)
    assert tracking.permutation == (1, 0)
    assert solver.ci is new and new[1].phase == 1
    aligned = tracking.states
    overlap = solver.overlap(old, aligned)
    assert np.all(np.diag(overlap) > .99)
    expected = np.asarray([[np.vdot(i, j) for j in vec] for i in mc.ci])
    assert_allclose(abs(overlap), abs(expected), atol=2e-9, rtol=0)
    assert_allclose(solver.overlap(new[1], permuted[0]), -1., atol=2e-11, rtol=0)
    first = solver.trans_rdm12(*old, 4, ne)[1]
    last = solver.trans_rdm12(*aligned, 4, ne)[1]
    before = fci.direct_spin1.trans_rdm12(*mc.ci, 4, ne)[1]
    after = fci.direct_spin1.trans_rdm12(*vec, 4, ne)[1]
    phase = np.sign(np.vdot(first, before) * np.prod(np.diag(expected)))
    assert_allclose(last, phase*after, atol=2e-9, rtol=0)
    assert_allclose(last, -np.prod(tracking.phases)*solver.trans_rdm12(*new, 4, ne)[1],
                    atol=1e-13, rtol=0)
    with pytest.raises(ValueError, match='energy gap'):
        solver.match_roots(old, new, gap_tol=10)
    with pytest.raises(ValueError, match='every converged root'):
        solver.match_roots(old, [new[0], new[0]])
    with pytest.raises(ValueError, match='order'):
        solver.kernel(h, g, 4, ne, ci0=permuted, ecore=e)


@requires_block2
def test_truncation_guard(tmp_path):
    mc = _reference(4, 0, 1)
    h, e = mc.get_h1eff()
    args = (h, mc.get_h2eff(), 4, mc.nelecas)
    solver = DMRGCI(mc.mol, bond_dim=4, max_memory=384, scratch=tmp_path,
                    discarded_tol=1e-12)
    with pytest.raises(RuntimeError, match='discarded weight'):
        solver.kernel(*args, ecore=e)
    assert not solver.converged and not solver.ci.converged
    assert solver.history.discarded_weight > solver.discarded_tol
    solver.strict = False
    energy, state = solver.kernel(*args, ecore=e)
    assert not solver.converged and not state.converged
    assert energy > mc.e_tot + 1e-8
    with pytest.raises(ValueError, match='converged'):
        solver.match_roots(state, state)


def test_fiedler_sign_fragments_and_laplacian_degeneracy():
    # A four-site path, a fully symmetric triangle and an isolated site.
    # The latter two have no preferred Fiedler order.
    n = 8
    h = np.zeros((n, n))
    g = np.zeros((n,)*4)
    for p, q in [(0, 5), (5, 2), (2, 6), (1, 4), (4, 7), (7, 1)]:
        h[p, q] = h[q, p] = -1
        for i, j in ((p, q), (q, p)):
            g[i, j, i, j] = g[i, j, j, i] = 1.
    expected = [0, 5, 2, 6, 1, 4, 7, 3]
    assert fiedler_order(h, g).tolist() == expected
    assert fiedler_order(h, ao2mo.restore(8, g, n)).tolist() == expected
    assert fiedler_order(h, 0.*g).tolist() == expected
    assert fiedler_order(h, 0.*g, one_electron=0.).tolist() == list(range(n))
    phase = np.array([1, -1, -1, 1, -1, 1, 1, -1])
    signs = np.outer(phase, phase)
    assert fiedler_order(h*signs, g*np.outer(signs, signs).reshape(g.shape)).tolist() == expected
    h[3, 5] = h[5, 3] = 1e-5
    assert fiedler_order(h, g, edge_tol=1e-11).tolist() == expected


@requires_block2
def test_fiedler_density_covariance(tmp_path):
    mc = _reference(4, 0, 1)
    h, e = mc.get_h1eff()
    g = ao2mo.restore(1, mc.get_h2eff(), 4)
    order = fiedler_order(h, g)
    signs = np.array([-1, 1, 1, -1])
    transform = np.eye(4)[:, order]*signs
    ht = transform.T @ h @ transform
    gt = ao2mo.incore.full(g, transform, compact=False)
    solver = DMRGCI(mc.mol, bond_dim=32, max_memory=384, scratch=tmp_path,
                    davidson_tol=1e-20)
    energy, state = solver.kernel(ht, gt, 4, mc.nelecas, ecore=e)
    assert_allclose(energy, mc.e_tot, atol=2e-11, rtol=0)
    ref = mc.fcisolver.make_rdm12(mc.ci, 4, mc.nelecas)
    d, pair = solver.make_rdm12(state, 4, mc.nelecas)
    assert_allclose(transform @ d @ transform.T, ref[0], atol=1e-9, rtol=0)
    assert_allclose(ao2mo.incore.full(pair, transform.T, compact=False).reshape(g.shape),
                    ref[1], atol=1e-9, rtol=0)

@requires_block2
def test_triplet_zero_projection(tmp_path):
    mc = _reference(4, 2, 1)
    h, e = mc.get_h1eff()
    solver = DMRGCI(mc.mol, bond_dim=32, spin=2, max_memory=384, scratch=tmp_path,
                    davidson_tol=1e-20)
    energy, state = solver.kernel(h, mc.get_h2eff(), 4, (2, 2), ecore=e)
    assert_allclose(energy, mc.e_tot, atol=1e-10, rtol=0)
    # Apply S_minus to the independently obtained M=1 FCI vector.
    lowered = sum(fci.addons.cre_b(fci.addons.des_a(mc.ci, 4, (3, 1), p), 4, (2, 1), p)
                  for p in range(4)) / np.sqrt(2.)
    assert_allclose(np.linalg.norm(lowered), 1., atol=1e-11, rtol=0)
    ref = fci.direct_spin1.make_rdm1s(lowered, 4, (2, 2))
    assert_allclose(solver.make_rdm1s(state, 4, (2, 2)), ref, atol=1e-9, rtol=0)
    assert_allclose(solver.spin_square(state, 4, (2, 2)), [2., 3.], atol=2e-11, rtol=0)


@requires_block2
def test_one_electron_ambiguous_roots(tmp_path):
    # Rotate the complete one-electron Hamiltonian through 45 degrees.
    # Each new eigenstate has equal overlap magnitude with both old ones.
    h = np.diag([-1., .8])
    t = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2.)
    g = np.zeros((2,)*4)
    solver = DMRGCI(nroots=2, bond_dim=8, scratch=tmp_path, max_memory=384)
    _, old = solver.kernel(h, g, 2, (0, 1))
    _, new = solver.kernel(t.T @ h @ t, g, 2, (0, 1))
    assert_allclose(abs(solver.overlap(old, new)), 1/np.sqrt(2), atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match='ambiguous'):
        solver.match_roots(old, new)
    with pytest.raises(ValueError, match='insufficient overlap'):
        solver.match_roots(old, new, min_overlap=.9)
    da, db = solver.make_rdm1s(old[0], 2, (0, 1))
    assert_allclose(da, 0., atol=2e-12)
    assert_allclose(db, np.diag([1., 0.]), atol=2e-12)
    d1, *higher = solver.trans_rdm1234(*old, 2, (0, 1))
    assert_allclose(np.linalg.norm(d1), 1., atol=2e-12)
    for d in higher:
        assert_allclose(d, 0., atol=2e-12)
