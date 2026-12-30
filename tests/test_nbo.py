"""Natural population analysis, NBOs and NLMOs against printed and independent references."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import cc, dft, fci, gto, mp, scf
from scipy.spatial.transform import Rotation

from electrolites import nbo

DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/nbo_reference.json').read_text())
FORMAMIDE = 'C 0 0 0; O 1.21 0 0; N -.7 1.15 0; H -.6 -.93 .1; H -1.71 1.13 0; H -.22 2.03 0'


def rhf(atom, basis, method=scf.RHF, grad=None, **kw):
    mf = method(gto.M(atom=atom, basis=basis, verbose=0, **kw))
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = grad
    mf.kernel()
    assert mf.converged
    return mf


def labels(o):
    return [' '.join(o.label(i).split()) for i in range(len(o.kind))]


@pytest.fixture(scope='module')
def amine():
    ref = DATA['methylamine']
    mf = rhf(ref['atom'], ref['basis'], unit=ref['unit'])
    return mf, nbo.nbo(mf), ref['nbo3']


@pytest.fixture(scope='module')
def formamide():
    mf = rhf(FORMAMIDE, 'def2-svp')
    return mf, nbo.nbo(mf)


# ------------------------------------------------- printed and external values
def test_nbo3_populations(amine):
    mf, r, ref = amine
    p = r.npa
    assert abs(mf.e_tot - ref['scf']) < 3e-8
    assert abs(p.charges - ref['charges']).max() < 1.1e-5
    assert abs(p.parts['core'][:2] - ref['core']).max() < 1.1e-5
    w = p.wiberg
    assert abs(w[[0, 0, 0, 1], [1, 2, 3, 5]] - ref['wiberg_CN_CH_CH_NH']).max() < 6e-5
    assert p.configuration(0) == pytest.approx({'2s': 1.09, '2p': 3.35}, abs=.006)


def test_nbo3_orbitals(amine):
    _, r, ref = amine
    o = r[0]
    name = labels(o)
    nl = o.nlmo()
    for k, v in ref['occupancy'].items():
        assert abs(o.occupancy[name.index(k)] - v) < 1.1e-5
        assert abs(o.energy[name.index(k)] - ref['energy'][k]) < 1.1e-5
    for k, v in ref['nlmo_percent'].items():
        assert abs(100 * nl['parent'][name.index(k)] - v) < 3e-4
    e2 = {f"{name[x['donor']]} -> {name[x['acceptor']]}": x['energy'] for x in o.second_order(.1)}
    for k, v in ref['second_order'].items():       # the lone-pair entries differ by .03 and .01
        assert abs(e2[k] - v) < (.03 if k.startswith('LP') else .006)


def test_nbo3_deletions(amine):
    mf, r, ref = amine
    assert abs(nbo.delete(mf, r)['change']) < 1e-9
    x = nbo.delete(mf, r, lewis=True)
    assert abs(x['energy'] - ref['delete_lewis']) < 5e-8
    assert np.allclose(x['occupancy'][0], [2] * 9 + [0] * 19)
    x = nbo.delete(mf, r, fragments=[[0, 2, 3, 4], [1, 5, 6]])
    assert abs(x['energy'] - ref['delete_fragments']) < 5e-8


def test_core_first_methylamine(amine):
    """Core-first OWSO against the populations and energies in the NBO 7 manual."""
    mf, old, _ = amine
    ref = DATA['methylamine']['nbo7']
    r = nbo.nbo(mf, nao_method='core_first')
    assert old.npa.nao_method == 'reed' and r.npa.nao_method == 'core_first'
    assert abs(r.npa.parts['core'][:2] - ref['core']).max() < 5.1e-6
    assert abs(r.npa.charges - ref['charges']).max() < 5.3e-4
    assert abs(r.npa.charges - old.npa.charges).max() > .004
    assert abs(nbo.delete(mf, r, lewis=True)['energy'] - ref['delete_lewis']) < 2.1e-6
    o = r[0]
    j = next(i for i in range(o.nlewis, len(o.kind)) if o.atoms[i] == (0, 2))
    x = nbo.delete(mf, r, elements=[(o.kind.index('LP'), j)])
    assert abs(x['energy'] - ref['delete_lp_bd']) < 3.e-5
    # Frozen core subspace from the two isolated s-channel eigenproblems.
    from scipy.linalg import eigh
    s = mf.get_ovlp()
    d = s @ mf.make_rdm1() @ s
    core = np.zeros((len(s), 2))
    for a in range(2):
        ids = [i for i, (atom, _, shell, _) in enumerate(mf.mol.ao_labels(fmt=False))
               if atom == a and shell.endswith('s')]
        ix = np.ix_(ids, ids)
        core[ids, a] = eigh(d[ix], s[ix])[1][:, -1]
    q = core @ np.linalg.solve(core.T @ s @ core, core.T @ s)
    c = r.npa.coeff[:, r.npa.kind == 'core']
    assert abs(q @ c - c).max() < 1.e-10
    old_core = old.npa.coeff[:, r.npa.kind == 'core']
    assert abs(q @ old_core - old_core).max() > 1.e-5


def test_core_first_orca_table_and_rotation():
    d = DATA['formaldehyde']
    ref = d['nbo7']
    mf = rhf(d['atom'], d['basis'], unit=d['unit'])
    r = nbo.nbo(mf, nao_method='core_first', project_1c=True)
    p, o = r.npa, r[0]
    assert abs(p.parts['core'][:2] - ref['core']).max() < 5.1e-6
    assert abs(p.charges - ref['charges']).max() < 1.6e-4
    assert abs(o.non_lewis - ref['non_lewis']) < 7.e-6
    for label, target in ref['occupancy'].items():
        key = label[:-2] if label.endswith((' a', ' b')) else label
        found = [o.occupancy[i] for i, text in enumerate(labels(o)) if text == key]
        assert abs(sorted(found, reverse=True)[int(label.endswith(' b'))] - target) < 1.1e-5
    assert abs(o.second_order()[0]['energy'] - ref['lp_to_ch']) < .006
    rot = Rotation.from_euler('xyz', [.38, .86, -.27]).as_matrix()
    xyz = mf.mol.atom_coords(unit='Ang') @ rot
    order = [3, 1, 2, 0]
    other = rhf([(mf.mol.atom_symbol(i), xyz[i]) for i in order], d['basis'])
    b = nbo.npa(other, nao_method='core_first')
    assert abs(p.charges[order] - b.charges).max() < 1.e-8
    assert abs(p.wiberg[np.ix_(order, order)] - b.wiberg).max() < 1.e-8
    assert abs(p.coeff.T @ p.s @ p.coeff - np.eye(len(p.s))).max() < 1.e-10


def test_core_first_limits():
    h2 = rhf('H 0 0 0; H 0 0 .7', 'cc-pvdz')
    assert np.allclose(nbo.npa(h2).charges, nbo.npa(h2, nao_method='core_first').charges)
    with pytest.raises(ValueError, match='nao_method'):
        nbo.npa(h2, nao_method='unknown')
    repeated = gto.M(atom='He 0 0 0', basis={'He': [[0, [1., 1.]], [0, [1., 1.]]]},
                     verbose=0)
    with pytest.raises(ValueError, match='independent'):
        nbo.npa(repeated, np.eye(2), nao_method='core_first')


@pytest.mark.parametrize('name', list(DATA['janpa']))
def test_janpa_charges(name):
    ref = DATA['janpa'][name]
    mf = rhf(ref['atom'], ref['basis'], charge=ref['charge'])
    assert abs(mf.e_tot - ref['energy']) < 1e-8
    assert abs(nbo.npa(mf).charges - ref['npa']).max() < 1e-7


def test_benzene_threshold():
    a = np.arange(6) * np.pi / 3
    ring = np.array([np.cos(a), np.sin(a), 0 * a]).T
    mf = rhf([('C', x) for x in 1.4 * ring] + [('H', x) for x in 2.48 * ring], 'sto-3g')
    o = nbo.nbo(mf)[0]
    ref = DATA['benzene_sto3g']
    assert abs(o.trials[0]['rho'] - ref['cycle1']) < 2e-5
    assert abs(o.non_lewis - ref['accepted']) < 2e-5
    double = [o.atoms[i] for i in range(o.nlewis) if abs(o.occupancy[i] - 5 / 3) < 1e-4]
    assert double == [(0, 1), (2, 3), (4, 5)]
    swapped = nbo.nbo(mf, structure={'bond': {
        **{(i, (i + 1) % 6): 1 + i % 2 for i in range(6)}, **{(i, i + 6): 1 for i in range(6)}}})
    assert abs(swapped[0].non_lewis - o.non_lewis) < 1e-8


def test_methyl_radical_and_diborane():
    a = np.arange(3) * 2 * np.pi / 3
    atom = [('C', (0, 0, 0))] + [('H', x) for x in
                                 1.0736 * np.array([np.cos(a), np.sin(a), 0 * a]).T]
    r = nbo.nbo(rhf(atom, '6-31g*', scf.UHF, spin=1, cart=True))
    ref = DATA['methyl_uhf']
    assert [o.kind[:o.nlewis].count('LP') for o in r.orbitals] == [1, 0]
    assert abs(r[0].non_lewis - ref['alpha']) < 1e-5
    share = [o.polarization(o.kind.index('BD'))[0] for o in r.orbitals]
    assert np.allclose(share, ref['carbon_share'], atol=2e-4)
    atom = 'B .885 0 0; B -.885 0 0; H 0 0 .993; H 0 0 -.993; H 1.464 1.04 0;' \
           'H 1.464 -1.04 0; H -1.464 1.04 0; H -1.464 -1.04 0'
    o = nbo.nbo(rhf(atom, '3-21g'))[0]
    assert [o.kind[:8].count(k) for k in ('CR', 'BD', '3C')] == [2, 4, 2]
    assert o.non_lewis < .07 < 2 < o.trials[0]['rho']
    assert nbo.nbo(rhf(atom, '3-21g'), three_center=False)[0].non_lewis > 1


# ------------------------------------------------------------- exact relations
def test_sum_rules_and_unitarity(formamide):
    mf, r = formamide
    p, o, s = r.npa, r[0], mf.get_ovlp()
    eye = np.eye(mf.mol.nao)
    for c in (p.coeff, o.coeff, o.nlmo()['coeff']):
        assert abs(c.T @ s @ c - eye).max() < 1e-10
    assert abs(p.charges.sum()) < 1e-9
    assert abs(sum(p.parts.values()) - p.population).max() < 1e-12
    # idempotency: the squares of the elements of each row add to twice its diagonal
    own = [np.sum(p.dm[0][np.ix_(p.atom == a, p.atom == a)]**2) for a in range(6)]
    assert abs(p.wiberg.sum(axis=1) + own - 2 * p.population).max() < 1e-9
    # NLMOs span the occupied space and are doubly occupied
    n = o.nlmo()
    c = n['coeff'][:, :o.nlewis]
    assert abs(n['occupancy'][:o.nlewis] - 2).max() < 1e-9
    assert abs(2 * c @ c.T - mf.make_rdm1()).max() < 1e-9
    assert abs(o.occupancy[:o.nlewis].sum() + o.non_lewis - 24) < 1e-9
    assert (o.units() == 0).all() and 'E(2)' in r.report()


@pytest.mark.parametrize('cart', [False, True])
def test_rotation_translation_order(cart):
    basis = '6-311g(2df,p)'
    base = gto.M(atom=FORMAMIDE, basis=basis, verbose=0, cart=cart)
    order = [4, 2, 0, 5, 1, 3]
    xyz = base.atom_coords(unit='Ang') @ Rotation.from_euler('xyz', [.4, 1.1, -.7]).as_matrix()
    moved = [(base.atom_symbol(i), xyz[i] + [1.3, -2., .4]) for i in order]
    a = nbo.nbo(rhf(FORMAMIDE, basis, cart=cart))
    b = nbo.nbo(rhf(moved, basis, cart=cart))
    assert abs(a.npa.charges[order] - b.npa.charges).max() < 1e-6
    assert abs(a.npa.wiberg[np.ix_(order, order)] - b.npa.wiberg).max() < 1e-6
    assert np.allclose(np.sort(a[0].occupancy), np.sort(b[0].occupancy), atol=1e-6)
    assert abs(a[0].non_lewis - b[0].non_lewis) < 1e-6
    # includes empty Rydberg orbitals, which only their energy defines
    e2 = [[x['energy'] for x in r[0].second_order(0)] for r in (a, b)]
    assert np.allclose(*e2, atol=1e-5, rtol=0)


@pytest.mark.parametrize('atom, m', [('C 0 0 0; O .5 .6 .8', [0, 0, 0, 1, 1]),
                                     ('N 0 0 0; N .5 .6 .7', [0, 0, 0, 1, 1]),
                                     ('F 0 0 0; H .4 .5 .66', [0, 0, 1, 1])])
def test_sigma_and_pi_do_not_mix(atom, m):
    """All occupancies of a diatomic density are 2, so they do not separate sigma from pi."""
    mf = rhf(atom, 'def2-svp')
    o = nbo.nbo(mf)[0]
    axis = mf.mol.atom_coord(1) / np.linalg.norm(mf.mol.atom_coord(1))
    rot = np.einsum('x,xpq->pq', axis, mf.mol.intor('int1e_cg_irxp'))
    c = o.coeff[:, o.kind.index('LP'):o.nlewis]
    square = np.einsum('pi,pq,qi->i', c, -rot @ np.linalg.solve(mf.get_ovlp(), rot), c)
    assert np.allclose(np.sort(abs(square)), m, atol=1e-6)


def test_cartesian_functions():
    """r^2 S(l-2) combinations rotate as pure functions of lower l."""
    mol = gto.M(atom='Ne 0 0 0', basis={'Ne': [[4, [.8, 1.]]]}, cart=True, verbose=0)
    t, groups = nbo._pure_shells(mol)
    assert sorted(groups) == [(0, 0), (0, 2), (0, 4)] and np.linalg.matrix_rank(t) == 15
    x = np.random.default_rng(1).normal(size=(5, 3))
    ao = mol.eval_gto('GTOval_cart', x) @ t
    r2 = np.sum(x**2, axis=1)
    assert np.ptp(ao[:, groups[0, 0][0, 0]] / r2**2 / np.exp(-.8 * r2)) < 1e-10
    s = t.T @ mol.intor('int1e_ovlp') @ t
    for (_, ang), idx in groups.items():
        block = s[np.ix_(idx[0], idx[0])]
        assert abs(block - block[0, 0] * np.eye(2 * ang + 1)).max() < 1e-10 * block[0, 0]


def test_atom_and_separated_limit():
    mf = rhf('Ne 0 0 0', 'def2-tzvp')
    p = nbo.npa(mf)
    assert np.allclose(np.sort(p.occupancy[0])[::-1][:5], 2)
    assert p.parts['rydberg'][0] < 1e-9
    one = nbo.npa(rhf('O 0 0 0; H .96 0 0; H -.24 .93 0', 'def2-svp'))
    two = nbo.npa(rhf('O 0 0 0; H .96 0 0; H -.24 .93 0; He 0 0 40', 'def2-svp'))
    assert abs(two.charges - [*one.charges, 0]).max() < 1e-7


def test_two_electron_correlated_density():
    """Minimal-basis H2: the bond and antibond occupancies are the FCI ones."""
    mf = rhf('H 0 0 0; H 0 0 1.4', 'sto-3g')
    solver = fci.FCI(mf)
    dm = solver.make_rdm1(solver.kernel()[1], 2, 2)
    o = nbo.nbo(mf, mf.mo_coeff @ dm @ mf.mo_coeff.T)[0]
    assert o.kind == ['BD', 'BD*'] and o.fock is None
    assert np.allclose(o.occupancy, np.diag(dm)) and o.occupancy[1] > .05
    assert np.allclose(o.polarization(0), .5)


def test_correlated_densities(amine):
    mf, r, _ = amine
    for solver in (mp.MP2(mf).run(), cc.CCSD(mf).run()):
        dm = solver.make_rdm1(ao_repr=True)
        x = nbo.nbo(mf, dm)
        assert x[0].atoms == r[0].atoms and abs(x.npa.charges.sum()) < 1e-7
        assert .05 < x[0].non_lewis < .5
        n, t = x[0].nlewis, x[0].nlmo()['nbo_coeff']
        assert abs((t.T @ x[0].dm @ t)[:n, n:]).max() < 1e-10
        assert abs(x[0].nlmo()['occupancy'].sum() - 18) < 1e-6
        with pytest.raises(ValueError, match='Fock'):
            x[0].second_order()
        with_fock = nbo.nbo(mf.mol, dm, fock=mf.get_fock())
        assert with_fock[0].second_order()[0]['energy'] > 5


def test_nlmo_is_the_closest_transformation(formamide):
    """Any further rotation inside the Lewis space lowers the overlap with the NBOs."""
    o = formamide[1][0]
    t = o.nlmo()['nbo_coeff'][:, :o.nlewis]
    rng = np.random.default_rng(0)
    for _ in range(5):
        k = rng.normal(size=(o.nlewis,) * 2) * .02
        rot = np.linalg.qr(np.eye(o.nlewis) + k - k.T)[0]
        rot *= np.sign(np.diag(rot))
        assert np.trace((t @ rot)[:o.nlewis]) < np.trace(t[:o.nlewis])


def test_projected_one_center_and_jacobi(formamide):
    mf, old = formamide
    result = nbo.nbo(mf, project_1c=True)
    assert abs(result.npa.dm - old.npa.dm).max() < 1.e-12
    o, p = result[0], result.npa
    core = p.coeff[:, p.kind == 'core']
    overlap = core.T @ p.s @ o.coeff
    # Projection leaves the core exactly as the unhybridized NAOs.
    assert np.allclose(abs(overlap[:, :len(core.T)]), np.eye(len(core.T)), atol=1.e-12)
    assert abs(overlap[:, len(core.T):]).max() < 1.e-12
    assert abs(o.occupancy - old[0].occupancy).max() > 1.e-6
    nl = o.nlmo('jacobi')
    n, t = o.nlewis, nl['nbo_coeff']
    assert abs(t.T @ t - np.eye(len(t))).max() < 1.e-12
    assert abs((t.T @ o.dm @ t)[:n, n:]).max() < 3.e-12
    c = nl['coeff'][:, :n]
    assert abs(2 * c @ c.T - mf.make_rdm1()).max() < 1.e-9
    assert abs(t - o.nlmo()['nbo_coeff']).max() > 1.e-5
    with pytest.raises(ValueError, match='NLMO'):
        o.nlmo('unknown')


def test_jacobi_signed_permutations():
    # Shared and disjoint pivots with both signs. Distinct singular values
    # separate the blocks even for identical diagonal occupations.
    ab = .06 * np.array([[1., 1., 0.], [-1., 1., 0.], [1., 0., 1.]])
    p = np.block([[1.8 * np.eye(3), ab], [ab.T, .25 * np.eye(3)]])
    t = nbo._jacobi(p, 3)
    assert abs(t.T @ t - np.eye(6)).max() < 1.e-12
    assert abs((t.T @ p @ t)[:3, 3:]).max() < 3.e-12
    rng = np.random.default_rng(517)
    for _ in range(10):
        ids = np.r_[rng.permutation(3), rng.permutation(3)+3]
        q = np.eye(6)[:, ids] * rng.choice([-1, 1], size=6)
        assert abs(nbo._jacobi(q.T @ p @ q, 3) - q.T @ t @ q).max() < 1.e-12
    for n in (0, 6):
        assert np.array_equal(nbo._jacobi(p, n), np.eye(6))


def test_jacobi_correlated_and_single_pivot(amine):
    # A single pair has an analytic rotation even for a correlated density.
    d = np.array([[1.8, -.12], [-.12, .2]])
    theta = .5 * np.arctan2(-.24, 1.6)
    c, s = np.cos(theta), np.sin(theta)
    assert abs(nbo._jacobi(d, 1) - [[c, -s], [s, c]]).max() < 1.e-14
    mf = amine[0]
    o = nbo.nbo(mf, mp.MP2(mf).run().make_rdm1(ao_repr=True))[0]
    n = o.nlewis
    a = o.nlmo('jacobi')['nbo_coeff']
    assert abs((a.T @ o.dm @ a)[:n, n:]).max() < 3.e-12
    assert np.allclose(a[:, :n] @ a[:, :n].T,
                       o.nlmo()['nbo_coeff'][:, :n] @ o.nlmo()['nbo_coeff'][:, :n].T)


# ------------------------------------------------------- other wave functions
def test_open_shells():
    atom = 'O 0 0 0; O 0 0 1.21'
    a = nbo.nbo(rhf(atom, 'def2-svp', scf.UHF, spin=2))
    kinds = [[o.kind[:o.nlewis].count(k) for k in ('CR', 'LP', 'BD')] for o in a.orbitals]
    assert kinds == [[2, 6, 1], [2, 2, 3]]
    assert np.allclose(a.npa.spin, 1) and np.allclose(a.npa.charges, 0, atol=1e-9)
    mf = rhf(atom, 'def2-svp', scf.ROHF, spin=2)
    r = nbo.nbo(mf)
    fa, fb = mf.get_fock().focka, mf.get_fock().fockb
    for o, f in zip(r.orbitals, (fa, fb)):
        assert abs(o.coeff.T @ f @ o.coeff - o.fock).max() < 1e-10
    assert nbo.delete(mf, r, lewis=True)['change'] > 0
    x = nbo.delete(mf, r, elements=((), [(0, r[1].nlewis)]))
    assert np.allclose([y.sum() for y in x['occupancy']], [9, 7])


def test_hydrogen_atom_has_no_beta_orbitals():
    r = nbo.nbo(rhf('H 0 0 0', 'cc-pvdz', scf.UHF, spin=1))
    assert [o.kind[:o.nlewis] for o in r.orbitals] == [['LP'], []]
    assert np.allclose(r.npa.spin, 1) and np.allclose(r[1].nlmo()['occupancy'], 0)


def test_closed_shell_as_two_spin_blocks(formamide):
    mf, r = formamide
    u = nbo.nbo(scf.addons.convert_to_uhf(mf))
    assert np.allclose(u.npa.charges, r.npa.charges) and np.allclose(u.npa.wiberg, r.npa.wiberg)
    for o in u.orbitals:
        assert np.allclose(2 * o.occupancy, r[0].occupancy, atol=1e-7)
    e = [x[0].second_order(1)[0]['energy'] for x in (r, u)]
    assert abs(e[0] - 2 * e[1]) < 1e-5


def test_kohn_sham():
    mf = dft.RKS(gto.M(atom=FORMAMIDE, basis='def2-svp', verbose=0), xc='pbe0')
    mf.grids.level = 1
    mf.run(conv_tol=1e-9)
    r = nbo.nbo(mf)
    x = nbo.delete(mf, r, lewis=True)
    c = r[0].coeff[:, :r[0].nlewis]
    assert abs(x['energy'] - mf.energy_tot(dm=2 * c @ c.T)) < 1e-9 and x['change'] > 0
    first = r[0].second_order()[0]                 # amide resonance or n(O) -> CN*, CH*
    assert first['energy'] > 20 and r[0].kind[first['donor']] == 'LP'


def test_effective_core_ghost_and_valence():
    p = nbo.nbo(rhf('Cu 0 0 0; Cu 0 0 2.22', 'lanl2dz', ecp='lanl2dz'))
    assert np.allclose(p.npa.charges, 0, atol=1e-8)
    assert '4s' in p.npa.shell and '1s' not in p.npa.shell
    assert [p[0].kind[:19].count(k) for k in ('CR', 'LP', 'BD')] == [8, 10, 1]
    g = nbo.npa(rhf('He 0 0 0; ghost-He 0 0 1.5', 'cc-pvdz'))
    assert g.parts['valence'][1] == 0 and abs(g.charges.sum()) < 1e-10
    li = rhf('Li 0 0 0; F 0 0 1.56', 'def2-svp')
    assert nbo.npa(li).kind.tolist().count('valence') == 5
    assert nbo.npa(li, valence={'Li': '1s1p'}).kind.tolist().count('valence') == 8


def test_atomic_shell_table():
    """Core + valence shells hold the electrons of the neutral atom."""
    for z in range(1, 119):
        core, total = nbo._shells(z)
        room = [sum(n * 2 * (2 * k + 1) for k, n in enumerate(x)) for x in (core, total)]
        assert room[0] < z <= room[1]
    assert nbo._shells(26) == ((3, 2, 0, 0), (4, 2, 1, 0))
    assert nbo._shells(35) == ((3, 2, 1, 0), (4, 3, 1, 0))
    assert nbo._shells(79) == ((5, 4, 2, 1), (6, 4, 3, 1))


# ------------------------------------------------------------------- .47 file
def read_47(name):
    text, out = Path(name).read_text(), {}
    for part in text.split('$END')[:-1]:
        head, _, body = part.partition('$')[2].partition('\n' if '\n' in part.strip() else ' ')
        out[head.split()[0]] = body if len(head.split()) == 1 else head
    return out


def unpack(body, n, count=1):
    v = np.array(body.split(), float).reshape(count, -1)
    m = np.zeros((count, n, n))
    m[:, *np.tril_indices(n)] = v
    return m + np.tril(m, -1).transpose(0, 2, 1)


def test_archive_against_the_documented_sample(tmp_path):
    atom = 'C .745914 .011106 0; N -.721743 -.071848 0; H 1.042059 1.060105 0;' \
           'H 1.129298 -.483355 .892539; H 1.129298 -.483355 -.892539;' \
           'H -1.076988 .386322 -.827032; H -1.076988 .386322 .827032'
    mf = rhf(atom, '3-21g')
    nbo.write_47(tmp_path/'a.47', mf, title='Methylamine')
    d = read_47(tmp_path/'a.47')
    sample = dict(OVERLAP=[1, .191447444408, 1],
                  DENSITY=[2.03642496554, .110916720865, .103889621321],
                  FOCK=[-11.1276104122, -2.85894568529, -.895997224316],
                  KINETIC=[16.5789737789, -1.43502704294, 1.35736735277])
    for k, v in sample.items():
        assert abs(np.array(d[k].split()[:3], float) - v).max() < 2e-6
    s, p, f = (unpack(d[k], 28)[0] for k in ('OVERLAP', 'DENSITY', 'FOCK'))
    assert abs(np.sum(s * p) - 18) < 1e-9
    c = np.array(d['LCAOMO'].split(), float).reshape(28, 28)       # one MO per row
    assert abs(c @ f @ c.T - np.diag(mf.mo_energy)).max() < 1e-7
    num = {k.split('=')[0].split()[-1]: None for k in d['CONTRACT'].split('\n') if '=' in k}
    assert list(num) == ['NSHELL', 'NEXP', 'NCOMP', 'NPRIM', 'NPTR', 'EXP', 'CS', 'CP']
    cs, cp = d['CONTRACT'].split('CS =')[1].split('CP =')
    assert abs(np.array(cs.split()[:3], float) - [.0617669074, .358794043, .700713084]).max() < 1e-7
    assert any(abs(np.array(cp.split()[i:i + 2], float) - [.236459947, .860618806]).max() < 1e-7
               for i in range(26))


@pytest.mark.parametrize('cart', [False, True])
def test_archive_labels(cart, tmp_path):
    """Rebuild the overlap from the labels and the contraction list."""
    mf = rhf('O 0 0 0; H .3 .5 .9', '6-31g(2df,p)', scf.UHF, spin=1, cart=cart)
    n = mf.mol.nao
    nbo.write_47(tmp_path/'b.47', mf)
    d = read_47(tmp_path/'b.47')
    assert 'OPEN' in d['GENNBO'] and 'BOHR' in d['GENNBO']
    s, p = unpack(d['OVERLAP'], n)[0], unpack(d['DENSITY'], n, 2)
    assert np.allclose(np.diag(s), 1) and np.allclose(np.einsum('xij,ij->x', p, s), (5, 4))
    center = np.array(d['BASIS'].split('CENTER =')[1].split('LABEL')[0].split(), int)
    label = np.array(d['BASIS'].split('LABEL =')[1].split(), int)
    ao = mf.mol.ao_labels(fmt=False)
    assert (center == [x[0] + 1 for x in ao]).all()
    shapes = {'xy': 201, 'xz': 202, 'yz': 203, 'x2-y2': 204, 'z^2': 205} if not cart else \
        {'xx': 201, 'xy': 202, 'xz': 203, 'yy': 204, 'yz': 205, 'zz': 206}
    for x, k in zip(ao, label):
        if x[2][-1] == 'd':
            assert k == shapes[x[3]] + (0 if cart else 50)
    if not cart:
        f = [k for x, k in zip(ao, label) if x[2][-1] == 'f']
        assert f == [357, 355, 353, 351, 352, 354, 356]     # m = -3 ... 3


# --------------------------------------------------------------------- errors
def test_errors(amine):
    mf, r, _ = amine
    for kw in (dict(threshold=2.5), dict(lowest=1.95), dict(projection=0),
               dict(structure={'lone': {1: 1}}), dict(structure={'bond': {(0, 9): 1}})):
        with pytest.raises(ValueError):
            nbo.nbo(mf, **kw)
    with pytest.raises(ValueError, match='pass an SCF'):
        nbo.npa(mf.mol)
    with pytest.raises(ValueError, match='electrons'):
        nbo.nbo(mf, .97 * mf.make_rdm1())
    for incomplete in (scf.RHF(mf.mol), scf.RHF(mf.mol).set(max_cycle=1).run()):
        with pytest.raises(ValueError, match='converge'):
            nbo.npa(incomplete)
    with pytest.raises(ValueError, match='off-diagonal'):
        nbo.delete(mf, r, elements=[(1, 1)])
    with pytest.raises(ValueError, match='range'):
        nbo.delete(mf, r, orbitals=[99])
    with pytest.raises(ValueError, match='valence'):
        nbo.npa(mf, valence={'C': 'sp'})


def test_bad_search_and_deletions(amine):
    mf, r, _ = amine
    for rule in ({'bonds': {}}, {'lone': {1: -.5}}, {'bond': {(0, 0): 2}},
                 {'bond': {1: 2}}, {'bond': {(0, 1): 1, (1, 0): 1}}):
        with pytest.raises(ValueError):
            nbo.nbo(mf, structure=rule)
    for valence in ('', '1s2s', '1c'):
        with pytest.raises(ValueError, match='valence'):
            nbo.npa(mf, valence={'C': valence})
    with pytest.raises(ValueError, match='non-Lewis'):
        nbo.delete(mf, r, orbitals=[0])
    with pytest.raises(ValueError, match='disjoint'):
        nbo.delete(mf, r, fragments=[(0, 1), (1, 2)])
    with pytest.raises(ValueError, match='pairs'):
        nbo.delete(mf, r, elements=[(1, 2, 3)])
    for invalid in (np.array([[np.nan]]), mf.get_fock()*1j, np.tril(mf.get_fock())):
        with pytest.raises(ValueError, match='Fock'):
            nbo.nbo(mf, fock=invalid)
    with pytest.raises(ValueError, match='Fock'):
        nbo.delete(mf, nbo.nbo(mf, fock=mf.get_fock() + mf.get_ovlp()))
    dm = mf.make_rdm1()
    c = mf.mo_coeff[:, [0, -1]]
    other = nbo.nbo(mf, dm + .001 * (c * [-1, 1]) @ c.T, fock=mf.get_fock())
    with pytest.raises(ValueError, match='belong'):
        nbo.delete(mf, other)


# ------------------------------------------------------------------------ GPU
def _gpu():
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason='no CUDA device')
@pytest.mark.parametrize('spin', [0, 1])
def test_gpu_scf_objects(spin, tmp_path):
    from gpu4pyscf import scf as gscf
    atom = 'O 0 0 0; H .96 0 0; H -.24 .93 0'
    kw = dict(charge=spin, spin=spin, grad=1e-8)       # orbital energies are first order in it
    a = rhf(atom, 'def2-svp', scf.UHF if spin else scf.RHF, **kw)
    b = rhf(atom, 'def2-svp', gscf.UHF if spin else gscf.RHF, **kw)
    ra, rb = nbo.nbo(a), nbo.nbo(b)
    assert abs(ra.npa.charges - rb.npa.charges).max() < 1e-7
    assert abs(ra[0].energy - rb[0].energy).max() < 1e-6
    x, y = nbo.delete(a, ra, lewis=True), nbo.delete(b, rb, lewis=True)
    assert abs(x['energy'] - y['energy']) < 1e-7
    extra = dict(nao_method='core_first', project_1c=True)
    for oa, ob in zip(nbo.nbo(a, **extra).orbitals, nbo.nbo(b, **extra).orbitals):
        na, nb = oa.nlmo('jacobi'), ob.nlmo('jacobi')
        assert abs(na['parent'][:oa.nlewis] - nb['parent'][:ob.nlewis]).max() < 2.e-7
    nbo.write_47(tmp_path/'g.47', b)
    assert 'FOCK' in read_47(tmp_path/'g.47')
