"""Nonorthogonal determinants against FCI expansions and exact models."""
import json

import numpy as np
import pytest
from pyscf import ao2mo, dft, fci, gto, mcscf, scf

from benchmarks.nonorthogonal import DATA, compare, run
from electrolites import nonorthogonal as no


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H 0 .8 .6; H .1 -.7 .5', basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


@pytest.fixture(scope='module')
def h3():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.1; H 0 .9 .4', charge=1, basis='6-31g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13)


def det(mol, a, b, energy=None):
    return no.State(mol, ((a, b),), np.ones(1), energy)


def orth(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)))[0]


def fci_vector(state, basis):
    """CI vector over the orthonormal basis from the minors of each block."""
    n = basis.shape[1]
    s = basis.T @ state.mol.intor('int1e_ovlp')
    total = 0
    for c, pair in zip(state.coeff, state.orbitals):
        minors = []
        for orb in pair:
            m = s @ orb
            strings = fci.cistring.make_strings(range(n), orb.shape[1])
            minors.append([np.linalg.det(m[[i for i in range(n) if x >> i & 1]]) for x in strings])
        total = total+c*np.outer(*minors)
    return total


def fci_elements(mf, a, b, origin):
    mol, c, ne = mf.mol, mf.mo_coeff, a.nelec
    n = mol.nao
    va, vb = fci_vector(a, c), fci_vector(b, c)
    h = c.T @ mf.get_hcore() @ c
    h2 = fci.direct_spin1.absorb_h1e(h, ao2mo.restore(1, ao2mo.kernel(mol, c), n), n, ne, .5)
    ovlp = np.vdot(va, vb)
    dm = c @ fci.direct_spin1.trans_rdm1(va, vb, n, ne) @ c.T
    with mol.with_common_origin(origin):
        r = mol.intor('int1e_r')
    nuc = mol.atom_charges() @ (mol.atom_coords()-origin)
    return dict(overlap=ovlp, s2=np.vdot(va, fci.spin_op.contract_ss(vb, n, ne)),
                hamiltonian=(np.vdot(va, fci.direct_spin1.contract_2e(h2, vb, n, ne))
                             + mol.energy_nuc()*ovlp),
                dipole=nuc*ovlp-np.einsum('xpq,qp->x', r, dm),
                gradient=-np.einsum('xpq,qp->x', mol.intor('int1e_ipovlp'), dm))


def assert_fci(mf, a, b):
    origin = np.array([.3, -1., 2.])
    m = no.matrices([a, b], scf.UHF(mf.mol), origin=origin)
    for key, value in fci_elements(mf, a, b, origin).items():
        np.testing.assert_allclose(m[key][..., 0, 1], value, atol=1e-11, rtol=0, err_msg=key)
        np.testing.assert_allclose(m[key][..., 1, 0], -value if key == 'gradient' else value,
                                   atol=1e-11, rtol=0)
    return m


@pytest.mark.parametrize('nelec', [(5, 5), (6, 4), (3, 1), (2, 0)])
def test_general_pairs_match_fci(water, nelec):
    rng, c, n = np.random.default_rng(3), water.mo_coeff, water.mol.nao
    a, b = (det(water.mol, *(c @ np.linalg.qr(np.eye(n)+.2*rng.normal(size=(n, n)))[0][:, :k]
                             for k in nelec)) for _ in range(2))
    m = assert_fci(water, a, b)
    assert abs(m['overlap'][0, 1]) > 1e-3


@pytest.mark.parametrize('zeros', [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2)])
@pytest.mark.parametrize('tilt', [0., 1e-9, 1e-4])
def test_rank_deficient_pairs_match_fci(water, zeros, tilt):
    """Exactly zero singular values, and values just above zero."""
    rng, n, nelec = np.random.default_rng(5), water.mol.nao, (3, 3)
    a, b = [], []
    for k, z in zip(nelec, zeros):
        c = water.mo_coeff @ orth(rng, n)
        left, right = c[:, :k], c[:, :k].copy()
        right[:, 0] = np.cos(.4)*c[:, 0]+np.sin(.4)*c[:, n-1]
        for t in range(z):
            right[:, k-1-t] = np.sin(tilt)*c[:, k-1-t]+np.cos(tilt)*c[:, k+t]
        a.append(left @ orth(rng, k))
        b.append(right @ orth(rng, k))
    a, b = det(water.mol, *a), det(water.mol, *b)
    m = assert_fci(water, a, b)
    size = np.max(abs(m['hamiltonian'][0, 1]))
    if sum(zeros) == 3 and tilt == 0:
        assert size < 1e-12
    elif sum(zeros) < 3:
        assert size > 1e-5


def test_small_value_split_does_not_change_the_result(water):
    rng, c = np.random.default_rng(8), water.mo_coeff
    s, eri = water.mol.intor('int1e_ovlp'), water.mol.intor('int2e')
    a, b = ([(c @ orth(rng, 7))[:, :3] for _ in range(2)] for _ in range(2))

    def jk(p):
        return (np.einsum('ijkl,alk->aij', eri, p), np.einsum('iljk,alj->aik', eri, p))

    # Values from no explicit pair to all pairs summed one by one.
    values = [no._two_electron(no._pair(a, b, s, small)[3], jk) for small in (0., .1, .5, 2.)]
    np.testing.assert_allclose(values, values[0], atol=1e-10, rtol=0)


def test_orthogonal_limit_is_slater_condon(water):
    mol, c, eri = water.mol, water.mo_coeff, ao2mo.restore(1, ao2mo.kernel(water.mol,
                                                                           water.mo_coeff), 7)
    ground = no.from_scf(water)

    def excite(moves):
        occ = np.array([[1.]*5+[0.]*2]*2)
        for s, i, a in moves:
            occ[s, i], occ[s, a] = 0, 1
        return no.from_orbitals(mol, np.array([c, c]), occ)

    one, same, mixed = excite([(0, 3, 5)]), excite([(0, 3, 5), (0, 4, 6)]), \
        excite([(0, 3, 5), (1, 4, 6)])
    h = no.matrices([ground, one, same, mixed], water)['hamiltonian']
    assert h[0, 0] == pytest.approx(water.e_tot, abs=1e-10)
    assert abs(h[0, 1]) < 1e-8          # Brillouin
    assert abs(abs(h[0, 2])-abs(eri[3, 5, 4, 6]-eri[3, 6, 4, 5])) < 1e-10
    assert abs(abs(h[0, 3])-abs(eri[3, 5, 4, 6])) < 1e-10
    e = water.mo_energy
    assert h[1, 1]-h[0, 0] == pytest.approx(e[5]-e[3]-eri[3, 3, 5, 5]+eri[3, 5, 3, 5], abs=1e-9)
    s, d = no.pair_density(ground, one)
    assert abs(s) < 1e-13
    np.testing.assert_allclose(abs(d[0]), abs(np.outer(c[:, 5], c[:, 3])), atol=1e-12)


def test_rotation_phase_translation_and_origin(h3):
    rng, mol = np.random.default_rng(2), h3.mol
    c = h3.mo_coeff
    a = det(mol, *(c @ orth(rng, 6)[:, :1] for _ in range(2)), -1.)
    b = det(mol, *(c @ orth(rng, 6)[:, :1] for _ in range(2)), -.4)
    ref = no.transition(a, b)
    assert abs(ref['overlap']) > 1e-3
    s = mol.intor('int1e_ovlp')
    assert abs(np.einsum('pq,xqp->', s, ref['density'])) < 1e-12
    flipped = no.transition(det(mol, -a.orbitals[0][0], a.orbitals[0][1], -1.), b)
    np.testing.assert_allclose(flipped['dipole'], -ref['dipole'], atol=1e-12)
    far = no.transition(a, b, origin=(5., -3., 8.))
    np.testing.assert_allclose(far['dipole'], ref['dipole'], atol=1e-11)
    # The raw total dipole of an ion moves by the charge times the overlap.
    raw = no.transition(a, b, orthogonalize=None, origin=(5., -3., 8.))
    base = no.transition(a, b, orthogonalize=None, origin=(0., 0., 0.))
    np.testing.assert_allclose(raw['dipole']-base['dipole'],
                               -ref['overlap']*np.array([5., -3., 8.]), atol=1e-11)
    np.testing.assert_allclose(raw['gradient'], base['gradient'], atol=1e-12)
    moved = mol.copy()
    moved.set_geom_(mol.atom_coords()+[1., 2., 3.], unit='Bohr')
    shifted = no.transition(det(moved, *a.orbitals[0], -1.), det(moved, *b.orbitals[0], -.4))
    for key in ('dipole', 'gradient', 'f_length', 'f_velocity'):
        np.testing.assert_allclose(shifted[key], ref[key], atol=1e-11)


def test_occupied_rotations_with_several_electrons(water):
    rng, c = np.random.default_rng(4), water.mo_coeff
    a, b = ([(c @ orth(rng, 7))[:, :4] for _ in range(2)] for _ in range(2))
    ref = no.matrices([det(water.mol, *a), det(water.mol, *b)], water)
    u = [orth(rng, 4) for _ in range(2)]
    phase = np.prod([np.linalg.det(x) for x in u])
    new = no.matrices([det(water.mol, *(x @ y for x, y in zip(a, u))), det(water.mol, *b)], water)
    for key in ref:
        np.testing.assert_allclose(new[key][..., 0, 1], phase*ref[key][..., 0, 1], atol=1e-10)
        np.testing.assert_allclose(new[key][..., 0, 0], ref[key][..., 0, 0], atol=1e-10)


def test_symmetric_and_schmidt_orthogonalization():
    s, d = .3, np.array([[1.2, .7], [.7, -.4]])
    x = no.orthogonalizer([[1, s], [s, 1]])
    # Closed form for two states.
    assert (x.T @ d @ x)[0, 1] == pytest.approx((.7-s*(1.2-.4)/2)/(1-s*s))
    y = no.orthogonalizer([[1, s], [s, 1]], 'schmidt')
    np.testing.assert_allclose(y[:, 0], [1, 0])
    assert (y.T @ d @ y)[0, 1] == pytest.approx((.7-s*1.2)/np.sqrt(1-s*s))
    with pytest.raises(ValueError):
        no.orthogonalizer([[1, 1], [1, 1]])


def test_transition_density_of_bourne_worster(water):
    """J. Chem. Phys. 154, 124106, Eq. 9, for two overlapping determinants."""
    rng = np.random.default_rng(3)
    c = water.mo_coeff
    a, b = (det(water.mol, *(c @ orth(rng, 7)[:, :5] for _ in range(2)), energy=e) for e in (0, 1))
    s, d21 = no.pair_density(a, b)
    d11, d22 = (no.pair_density(x, x)[1] for x in (a, b))
    x = np.sqrt((1+s)/(1-s))
    want = ((1-x*x)*(d11+d22)+(1+x)**2*d21+(1-x)**2*d21.transpose(0, 2, 1))/(4*(1+s))
    assert abs(s) > 1e-3
    np.testing.assert_allclose(no.transition(a, b)['density'], want, atol=1e-12)


def test_noci_bounds_and_complete_space(h3):
    rng, mol, c = np.random.default_rng(9), h3.mol, h3.mo_coeff
    exact = fci.FCI(h3).set(nroots=36).kernel()[0]
    states = [no.from_scf(h3)]
    states += [det(mol, *(c @ orth(rng, 6)[:, :1] for _ in range(2))) for _ in range(41)]
    last = np.inf
    for n in (1, 3, 8, 20):
        r = no.noci(states[:n], h3)
        assert np.all(r['energy'] >= exact[:len(r['energy'])]-1e-10)
        assert r['energy'][0] <= last+1e-10
        last = r['energy'][0]
    assert no.noci(states[:1], h3)['energy'][0] == pytest.approx(h3.e_tot, abs=1e-10)
    full = no.noci(states, h3, lindep=1e-10)
    assert full['rank'] == 36
    np.testing.assert_allclose(full['energy'], exact, atol=1e-8)
    s = .5*(np.sqrt(1+4*full['s2'])-1)
    np.testing.assert_allclose(s[:4], np.round(s[:4]), atol=1e-7)
    # The roots are states themselves.
    m = no.matrices(full['states'][:2], h3)
    np.testing.assert_allclose(m['overlap'], np.eye(2), atol=1e-7)
    np.testing.assert_allclose(m['hamiltonian'], np.diag(exact[:2]), atol=1e-7)
    np.testing.assert_allclose(m['dipole'], full['dipole'][:, :2, :2], atol=1e-7)


def test_repeated_determinant_in_one_state(h3):
    a = no.from_scf(h3)
    half = no.State(a.mol, a.orbitals*2, np.array([.5, .5]))
    m = no.matrices([half, a], h3)
    np.testing.assert_allclose(m['overlap'], np.ones((2, 2)), atol=1e-12)
    np.testing.assert_allclose(m['hamiltonian'], h3.e_tot, atol=1e-10)


def test_half_projected_singlet(water):
    c = water.mo_coeff
    occ = np.array([[1, 1, 1, 1, 0, 1, 0], [1, 1, 1, 1, 1, 0, 0]])
    e = [no.matrices([no.from_orbitals(water.mol, np.array([c, c]), o)], water)
         ['hamiltonian'][0, 0] for o in (occ, np.array([[1]*6+[0], [1]*4+[0]*3]))]
    mixed = no.from_orbitals(water.mol, np.array([c, c]), occ, e[0])
    s = no.singlet(mixed, e[1])
    m = no.matrices([no.from_scf(water), s], water)
    # With frozen orbitals the purified energy is the exact expectation value.
    assert m['hamiltonian'][1, 1] == pytest.approx(s.energy, abs=1e-10)
    assert abs(m['s2'][1, 1]) < 1e-12
    assert no.matrices([mixed])['s2'][0, 0] == pytest.approx(1)
    ref = no.matrices([no.from_scf(water), mixed])
    np.testing.assert_allclose(m['dipole'][:, 0, 1], np.sqrt(2)*ref['dipole'][:, 0, 1], atol=1e-10)


def test_gmh_two_and_many_states():
    rng = np.random.default_rng(6)
    h, mu = np.array([[.1, .013], [.013, .16]]), np.array([-2., 3.5])
    axis = np.array([1., 2., -2.])/3
    e, u = np.linalg.eigh(h)
    r = no.gmh(e, axis[:, None, None]*((u.T*mu) @ u))
    np.testing.assert_allclose([r['coupling'], r['coupling_norm']], .013, atol=1e-13)
    np.testing.assert_allclose(r['dipole'], mu, atol=1e-12)
    # Equal adiabatic dipoles: half of the splitting.
    r = no.gmh([0., .02], np.array([0, 0, 1.])[:, None, None]*np.array([[0, 2.], [2., 0]]))
    assert r['coupling'] == pytest.approx(.01)
    # Two states share the donor site. They are eigenstates within the site.
    h = np.array([[.1, 0, .02], [0, .3, -.03], [.02, -.03, .2]])
    e, u = np.linalg.eigh(h)
    d = np.array([0, 0, 1.])[:, None, None]*((u.T*[1., 1., 4.]) @ u)
    r = no.gmh(e, d, direction=(0, 0, 1), blocks=[[0, 1], [2]])
    np.testing.assert_allclose(abs(r['hamiltonian']), abs(h), atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(r['hamiltonian']), e, atol=1e-12)
    # Root signs do not matter.
    sign = rng.choice([-1, 1], 3)
    r2 = no.gmh(e, d*sign*sign[:, None], direction=(0, 0, 1), blocks=[[0, 1], [2]])
    np.testing.assert_allclose(abs(r2['hamiltonian']), abs(h), atol=1e-12)
    with pytest.raises(ValueError):
        no.gmh(e, d, blocks=[[0, 1]])
    with pytest.raises(ValueError):
        no.gmh([0., 1., 2.], np.zeros((3, 3, 3)))


@pytest.mark.parametrize('kind', ['singlet', 'triplet', 'uhf'])
def test_tda_dipoles_match_determinant_sums(water, kind):
    mf = water
    if kind == 'uhf':
        mol = water.mol.copy()
        mol.charge, mol.spin = 1, 1
        mol.build()
        mf = scf.UHF(mol).run(conv_tol=1e-12)
    td = mf.TDA().set(nstates=3, conv_tol=1e-8, max_cycle=200)
    if kind != 'uhf':
        td.singlet = kind == 'singlet'
    td.kernel()
    e, d = no.tda_dipoles(td, origin=(0, 0, 0))
    c, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    if kind != 'uhf':
        c, occ = np.array([c, c]), np.array([occ > 0, occ > 0], dtype=int)
    states = [] if kind == 'triplet' else [no.from_orbitals(mf.mol, c, occ)]
    for x, _ in td.xy:
        x = x if kind == 'uhf' else (x, x if kind == 'singlet' else -x)
        orbitals, coeff = [], []
        for s in range(2):
            o, v = np.flatnonzero(occ[s] == 1), np.flatnonzero(occ[s] == 0)
            for i, p in np.ndindex(x[s].shape):
                pair = [c[0][:, occ[0] == 1], c[1][:, occ[1] == 1]]
                pair[s] = pair[s].copy()
                pair[s][:, i] = c[s][:, v[p]]
                assert len(o) == pair[s].shape[1]
                orbitals.append(tuple(pair))
                coeff.append(x[s][i, p])
        states.append(no.State(mf.mol, tuple(orbitals), np.array(coeff)))
    ref = no.matrices(states, origin=(0, 0, 0))
    np.testing.assert_allclose(ref['overlap'], np.eye(len(states)), atol=1e-7)
    np.testing.assert_allclose(d, ref['dipole'], atol=1e-7)
    assert len(e) == len(states)


def test_casscf_dipoles_give_the_field_response(water):
    mc = mcscf.CASCI(water, 4, 4)
    mc.fcisolver.nroots = 36
    mc.kernel()
    e, d = no.casscf_dipoles(mc, origin=(0, 0, 0))
    field = np.array([.01, -.02, .015])
    mf = water.copy()
    h = water.get_hcore()+np.einsum('x,xpq', field, water.mol.intor('int1e_r'))
    mf.get_hcore = lambda *_: h
    other = mcscf.CASCI(mf, 4, 4)
    other.fcisolver.nroots = 36
    other.kernel(water.mo_coeff)
    nuc = field @ (water.mol.atom_charges() @ water.mol.atom_coords())
    # All roots of the space: diagonalizing E - F d is exact.
    levels = np.linalg.eigvalsh(np.diag(e)-np.tensordot(field, d, 1))
    np.testing.assert_allclose(levels, other.e_tot-nuc, atol=1e-8)


def test_gmh_from_casscf_of_a_symmetric_dimer():
    mol = gto.M(atom='He 0 0 0; He 0 0 2.5', charge=1, spin=1, basis='6-31g', verbose=0)
    mf = scf.ROHF(mol).run()
    mc = mcscf.CASSCF(mf, 2, 3).state_average_([.5, .5])
    mc.kernel()
    e, d = no.casscf_dipoles(mc)
    r = no.gmh(e, d, direction=(0, 0, 1))
    assert r['coupling'] == pytest.approx(abs(e[1]-e[0])/2, abs=1e-8)
    # The hole sits on either atom, close to half the distance from the center.
    np.testing.assert_allclose(r['dipole'], np.array([-1, 1])*mol.atom_coord(1)[2]/2, rtol=.02)


def test_orca_reference():
    row = json.loads(DATA.read_text())['h2co_hf']
    error = compare(row, run(row))
    assert error['energy'] < 1e-8
    assert error['gap'] < 1e-5 and error['dipole'] < 2e-5 and error['gmh'] < 2e-5


def test_search_rejects_and_orders(water):
    states, records = no.search(water, 2)
    assert [r['status'] for r in records] == ['accepted']*2
    assert [s.energy for s in states] == sorted(s.energy for s in states)
    lines = no.spectrum(states)
    assert np.all(lines['energy'] > 0) and lines['dipole'].shape == (2, 3)
    failed = no.search(water, 1, max_cycle=1)
    assert len(failed[0]) == 1 and failed[1][0]['status'] == 'not converged'


def test_unsupported_input(water):
    g = no.from_scf(water)
    with pytest.raises(ValueError, match='plain molecular HF'):
        no.noci([g], dft.RKS(water.mol))
    with pytest.raises(ValueError, match='converge'):
        no.from_scf(scf.RHF(water.mol))
    with pytest.raises(ValueError, match='integer'):
        no.from_orbitals(water.mol, water.mo_coeff, water.mo_occ*.75)
    with pytest.raises(ValueError, match='orthonormal'):
        no.from_orbitals(water.mol, water.mo_coeff*1.1, water.mo_occ)
    with pytest.raises(ValueError, match='number of electrons'):
        no.matrices([g, det(water.mol, *(c[:, :4] for c in g.orbitals[0]))])
    other = water.mol.copy()
    other.set_geom_(water.mol.atom_coords()*1.1, unit='Bohr')
    with pytest.raises(ValueError, match='geometry'):
        no.matrices([g, det(other, *g.orbitals[0])])
    with pytest.raises(ValueError, match='TDDFT'):
        no.tda_dipoles(water.TDHF().set(nstates=2).run())
    # Different spin projections do not interact.
    c = water.mo_coeff
    m = no.matrices([g, det(water.mol, c[:, :6], c[:, :4])], water)
    assert m['overlap'][0, 1] == m['hamiltonian'][0, 1] == 0
