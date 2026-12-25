"""RAS / ORMAS CI and CASSCF (electrolites.ormas, docs/M4_ORMAS.md)."""
import itertools

import numpy as np
import pytest
from pyscf import ao2mo, ci, fci, gto, mcscf, scf
from pyscf.lo import Boys
from pyscf.lo.orth import vec_lowdin
from scipy.linalg import expm

from electrolites import ormas

SPACES = [([(6, 0, 12)], (3, 3)),
          ([(2, 2, 4), (2, 0, 4), (3, 0, 2)], (4, 3)),
          ([(3, 3, 4), (2, 1, 3), (1, 0, 1)], (3, 2)),
          ([(1, 0, 2), (1, 0, 1), (5, 0, 3)], (2, 0)),
          ([(2, 3, 4), (3, 0, 1), (2, 0, 2)], (2, 2)),
          # up to quadruple and
          # triple excitations out of three orbitals (CISDTQ, CISDT)
          (ormas.ras(6, 3, 4, 0, 4, 4), (3, 3)),
          (ormas.ras(6, 3, 3, 0, 4, 3), (3, 3))]


def random_hamiltonian(n, seed=1):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, n))
    g = rng.normal(size=(n*(n + 1)//2,)*2)*.2
    return h + h.T + np.diag(2.*np.arange(n)), ao2mo.restore(1, g + g.T, n)


@pytest.mark.parametrize('spaces,nelec', SPACES)
def test_against_the_projected_fci_matrix(spaces, nelec):
    n = sum(s[0] for s in spaces)
    h, g = random_hamiltonian(n)
    s, f = ormas.ORMASSolver(spaces), fci.direct_spin1.FCI()
    sp = s.space(n, nelec)
    # the determinants, chosen from all by counting electrons
    strs = [fci.cistring.make_strings(range(n), x) for x in nelec]
    masks, o = [], 0
    for m, lo, hi in spaces:
        masks.append((((1 << m) - 1) << o, lo, hi))
        o += m
    want = {i*len(strs[1]) + j for (i, a), (j, b) in
            itertools.product(enumerate(strs[0]), enumerate(strs[1]))
            if all(lo <= bin(a & k).count('1') + bin(b & k).count('1') <= hi
                   for k, lo, hi in masks)}
    addr = sp.fci_address()
    assert sorted(addr) == sorted(want)
    h2 = f.absorb_h1e(h, g, n, nelec, .5)
    eye = np.eye(sp.ndet)
    ref = np.array([f.contract_2e(h2, s.to_fci(x, n, nelec), n,
                                  nelec).ravel()[addr] for x in eye])
    mat = np.array([s.contract_2e(h2, x, n, nelec) for x in eye])
    assert abs(mat - ref).max() < 1e-11
    ss = np.array([s.contract_ss(x, n, nelec) for x in eye])
    ref_ss = np.array([fci.spin_op.contract_ss(
        s.to_fci(x, n, nelec), n, nelec).ravel()[addr] for x in eye])
    assert abs(ss - ref_ss).max() < 1e-12
    # the space is closed under S^2
    x = np.random.default_rng(2).normal(size=sp.ndet)
    full = fci.spin_op.contract_ss(s.to_fci(x, n, nelec), n, nelec)
    assert abs(np.linalg.norm(full) - np.linalg.norm(ss @ x)) < 1e-10
    assert abs(s.make_hdiag(h, g, n, nelec) - np.diag(ref)).max() < 1e-11
    w = np.linalg.eigvalsh(ref)
    e, c = s.kernel(h, g, n, nelec, nroots=2)
    assert abs(e - w[:2]).max() < 1e-10
    s.pspace_size = min(20, sp.ndet - 1)
    s.conv_tol = 1e-12
    e = s.kernel(h, g, n, nelec, nroots=2)[0]
    assert abs(e - w[:2]).max() < 1e-9

    a, b = c
    fa, fb = (np.ascontiguousarray(s.to_fci(x, n, nelec)) for x in c)
    for got, want in ((s.make_rdm12s(a, n, nelec), f.make_rdm12s(fa, n, nelec)),
                      (s.trans_rdm12s(a, b, n, nelec),
                       f.trans_rdm12s(fa, fb, n, nelec)),
                      (s.make_rdm12(a, n, nelec), f.make_rdm12(fa, n, nelec)),
                      (s.trans_rdm12(a, b, n, nelec),
                       f.trans_rdm12(fa, fb, n, nelec))):
        for x, y in zip(got, want):
            x, y = np.array(x), np.array(y)
            assert x.shape == y.shape and abs(x - y).max() < 1e-12


def test_threads_give_the_same(monkeypatch):
    spaces, nelec = ormas.ras(8, 4, 4, 2, 5, 3), (4, 4)
    n = 11
    h, g = random_hamiltonian(n)
    s = ormas.ORMASSolver(spaces)
    sp = s.space(n, nelec)
    assert sp.ndet > 20000                    # the threaded branch
    x = np.random.default_rng(0).normal(size=sp.ndet)
    y = s.contract_2e(g, x, n, nelec)
    d = s.make_rdm12(x, n, nelec)[1]
    ref = fci.direct_spin1.contract_2e(g, s.to_fci(x, n, nelec), n, nelec)
    assert abs(y - ref.ravel()[sp.fci_address()]).max() < 1e-10
    monkeypatch.setattr(ormas.lib, 'num_threads', lambda *a: 1)
    assert abs(s.contract_2e(g, x, n, nelec) - y).max() < 1e-10
    assert abs(s.make_rdm12(x, n, nelec)[1] - d).max() < 1e-8


def test_densities_are_energy_derivatives():
    spaces, nelec, n = [(2, 2, 4), (2, 1, 3), (2, 0, 2)], (3, 2), 6
    h, g = random_hamiltonian(n)
    s = ormas.ORMASSolver(spaces)
    d1, d2 = s.make_rdm12(s.kernel(h, g, n, nelec)[1], n, nelec)
    rng = np.random.default_rng(3)
    dh = rng.normal(size=(n, n))
    dh += dh.T
    dg = random_hamiltonian(n, 4)[1]
    for step in (1e-4, 5e-5):
        e = [s.kernel(h + x*dh, g, n, nelec)[0] for x in (step, -step)]
        assert abs((e[0] - e[1])/2/step - np.sum(d1*dh)) < 1e-6
        e = [s.kernel(h, g + x*dg, n, nelec)[0] for x in (step, -step)]
        assert abs((e[0] - e[1])/2/step - .5*np.sum(d2*dg)) < 1e-6


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='6-31g',
                verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


def test_cisd_limit(water):
    n, no = water.mol.nao, 5
    mc = ormas.restrict(mcscf.CASCI(water, n, 10),
                        ormas.ras(10, no, 2, 0, n - no, 2))
    mc.fcisolver.conv_tol = 1e-12
    ref = ci.CISD(water).run(conv_tol=1e-12)
    assert abs(mc.kernel()[0] - ref.e_tot) < 1e-8


def test_full_space_and_redundant_rotations(water):
    ref = mcscf.CASSCF(water, 6, 6).run(conv_tol=1e-10)
    mc = ormas.restrict(mcscf.CASSCF(water, 6, 6), [(2, 0, 4), (4, 0, 8)])
    mc.conv_tol = 1e-10
    mc.kernel()
    assert mc.converged and abs(mc.e_tot - ref.e_tot) < 1e-8
    assert ormas.rotation_pairs([(2, 0, 4), (4, 0, 8)], 6) == ()
    # 1 and 2 hold one electron together: they are one subspace
    assert ormas.rotation_pairs([(2, 3, 4), (3, 0, 1), (2, 0, 2)], 4) == (
        (0, 1), (0, 2))
    # (n1, n2) = (1, 1) but not (2, 0)
    assert ormas.rotation_pairs([(2, 2, 4), (3, 0, 1), (2, 0, 1)], 4) == (
        (0, 1), (0, 2), (1, 2))


def active_gradient(mc, sizes, step):
    """dE/dkappa of every active pair, the CI solved again."""
    cas = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
    cas.fcisolver = mc.fcisolver
    lab = np.repeat(np.arange(len(sizes)), sizes)
    nmo = mc.mo_coeff.shape[1]
    same, other = [0.], [0.]
    for p, q in itertools.combinations(range(mc.ncas), 2):
        k = np.zeros((nmo, nmo))
        k[mc.ncore + q, mc.ncore + p] = step
        k -= k.T
        e = [cas.kernel(mc.mo_coeff @ expm(x))[0] for x in (k, -k)]
        (same if lab[p] == lab[q] else other).append(abs(e[0] - e[1])/2/step)
    return max(same), max(other)


def test_casscf_is_stationary_in_the_active_rotations(water):
    # up to double excitations out of two orbitals; start from CASSCF(4,4)
    spaces = ormas.ras(4, 2, 2, 0, 2, 2)
    mo = mcscf.CASSCF(water, 4, 4).run().mo_coeff
    out = {}
    for rot in (True, False):
        mc = ormas.restrict(mcscf.CASSCF(water, 4, 4), spaces, rot)
        fci.addons.fix_spin_(mc.fcisolver, ss=0)
        if rot:
            mc = mc.newton()
        mc.fcisolver.conv_tol = 1e-13
        mc.conv_tol, mc.conv_tol_grad = 1e-10, 1e-5
        mc.kernel(mo)
        assert mc.converged
        assert abs(mc.fcisolver.spin_square(mc.ci, 4, (2, 2))[0]) < 1e-9
        out[rot] = [mc.e_tot] + [active_gradient(mc, (2, 2), h)
                                 for h in (2e-3, 1e-3)]
    for same, other in out[True][1:]:
        assert same < 1e-8 and other < 3e-6
    for same, other in out[False][1:]:
        assert same < 1e-8 and other > 1e-5     # left out: not stationary
    assert out[True][0] < out[False][0] - 1e-9


def test_rotation_within_subspaces(water):
    spaces = ormas.ras(8, 2, 1, 3, 2, 1)
    mc = ormas.restrict(mcscf.CASCI(water, 7, 8), spaces)
    mc.fcisolver.conv_tol = 1e-13
    e, _, c, mo = mc.kernel()[:4]
    rng = np.random.default_rng(5)
    u = np.zeros((7, 7))
    for a, b in ((0, 2), (2, 5), (5, 7)):
        k = rng.normal(size=(b - a, b - a))
        u[a:b, a:b] = expm(k - k.T)
    rot = mo.copy()
    rot[:, 1:8] = mo[:, 1:8] @ u
    e2, _, c2 = mc.kernel(rot)[:3]
    assert abs(e2 - e) < 1e-9
    c1 = mc.fcisolver.transform_ci_for_orbital_rotation(c, 7, (4, 4), u)
    assert abs(abs(c1 @ c2) - 1) < 1e-8
    k = np.zeros((7, 7))
    k[0, 3], k[3, 0] = .1, -.1
    with pytest.raises(ValueError, match='within the subspaces'):
        mc.fcisolver.transform_ci_for_orbital_rotation(c, 7, (4, 4), expm(k))


def test_states_and_spin(water):
    spaces = ormas.ras(4, 1, 1, 2, 2, 1)
    s = ormas.restrict(mcscf.CASCI(water, 5, 4), spaces)
    s.fcisolver.nroots = 8
    e, _, c = s.kernel()[:3]
    ss = [s.fcisolver.spin_square(x, 5, (2, 2))[0] for x in c]
    assert min(abs(x - 2) for x in ss) < 1e-6     # a triplet among the roots
    single = [x for x, y in zip(e, ss) if abs(y) < 1e-6]
    fci.addons.fix_spin_(s.fcisolver, ss=0, shift=.5)
    s.fcisolver.nroots = 2
    e0 = s.kernel()[0]
    assert abs(e0 - single[:2]).max() < 1e-7
    # triplet from Ms = 1 and Ms = 0
    t = ormas.restrict(mcscf.CASCI(water, 5, (3, 1)), spaces).kernel()[0]
    assert abs(t - min(x for x, y in zip(e, ss) if abs(y - 2) < 1e-6)) < 1e-7

    mc = ormas.restrict(mcscf.CASSCF(water, 5, 4), spaces)
    fci.addons.fix_spin_(mc.fcisolver, ss=0, shift=.5)
    mc = mcscf.state_average(mc, [.5, .5]).newton()
    mc.conv_tol, mc.conv_tol_grad = 1e-9, 1e-5
    mc.max_cycle_macro = 100
    mc.kernel()
    assert mc.converged
    assert abs(np.mean(mc.e_states) - mc.e_tot) < 1e-9
    g = mc.uniq_var_indices(13, 3, 5, None)[3:8, 3:8]
    assert g[1, 0] and g[4, 1] and not g[2, 1] and not g[4, 3]


def test_unsupported_input(water):
    with pytest.raises(ValueError, match='no occupation'):
        ormas.subspaces([(2, 5, 6)])
    with pytest.raises(ValueError, match='each subspace'):
        ormas.subspaces([(2, 1)])
    with pytest.raises(ValueError, match='hold the electrons'):
        ormas.ras(8, 2, 1, 1, 2, 1)
    with pytest.raises(ValueError, match='orbitals, the active space'):
        ormas.restrict(mcscf.CASCI(water, 5, 4), [(2, 0, 4), (2, 0, 4)])
    with pytest.raises(ValueError, match='no determinant'):
        ormas.restrict(mcscf.CASCI(water, 4, 4), [(2, 0, 1), (2, 0, 2)])
    s = ormas.ORMASSolver([(2, 0, 4), (2, 0, 1)])
    with pytest.raises(ValueError, match='CI vector'):
        s.make_rdm1(np.ones(3), 4, (1, 1))
    with pytest.raises(NotImplementedError):
        s.make_rdm123(np.ones(3), 4, (1, 1))


def test_published_ormas_scf_energy():
    """Water, cc-pVQZ, 8 electrons in 6 orbitals: two lone pairs and two OH
    bonds with their antibonds, two electrons each.  Determinants and energy
    of J. Ivanic, J. Chem. Phys. 119, 9364 (2003), Table II (geometry given
    to 0.001 A and 0.1 degrees)."""
    r, a = .961, np.radians(103.4/2)
    y, z = r*np.sin(a), r*np.cos(a)
    mol = gto.M(atom=[['O', (0, 0, 0)], ['H', (0, y, z)], ['H', (0, -y, z)]],
                basis='cc-pvqz', verbose=0)
    mf = scf.RHF(mol).run()
    s, occ, vir = mf.get_ovlp(), mf.mo_coeff[:, 1:5], mf.mo_coeff[:, 5:]
    k = np.random.default_rng(1).normal(size=(4, 4))
    loc = Boys(mol, occ).kernel(occ @ expm(k - k.T))
    y = np.einsum('mi,mn,ni->i', loc, mol.intor('int1e_r')[1], loc)
    lone1, lone2 = np.argsort(abs(y))[:2]
    bonds = loc[:, [np.argmax(y), np.argmin(y)]]
    # antibonds: the virtual part of 1s on each H
    h = np.eye(mol.nao)[:, [mol.search_ao_label(f'{i} H 1s')[0] for i in (1, 2)]]
    anti = vir @ (vir.T @ s @ h)
    anti = vec_lowdin(anti, s)
    act = np.column_stack((loc[:, lone1], loc[:, lone2], bonds[:, 0],
                           anti[:, 0], bonds[:, 1], anti[:, 1]))
    u = np.linalg.svd(vir.T @ s @ anti)[0]
    mo = np.hstack((mf.mo_coeff[:, :1], act, vir @ u[:, 2:]))
    mc = ormas.restrict(mcscf.CASSCF(mf, 6, 8),
                        [(1, 2, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2)])
    assert mc.fcisolver.space(6, (4, 4)).ndet == 18
    fci.addons.fix_spin_(mc.fcisolver, ss=0)
    mc = mc.newton()
    mc.kernel(mo)
    assert mc.converged
    assert abs(mc.e_tot + 76.116511) < 1.5e-6
