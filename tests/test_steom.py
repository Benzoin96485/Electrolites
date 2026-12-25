"""STEOM-CCSD and IH-FSMR-CCSD against explicit Fock-space matrices and exact limits."""
from functools import reduce
from itertools import combinations

import numpy as np
import pytest
from pyscf import ao2mo, cc, gto, scf
from scipy.linalg import expm

from electrolites import steom

WATER = 'O 0 0 0; H 0 .757 .587; H .015 -.757 .587'


def ccsd(atom, basis, frozen=None, unit='A', mo=None, df=False):
    mol = gto.M(atom=atom, basis=basis, unit=unit, verbose=0)
    mf = scf.RHF(mol)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)
    c = cc.CCSD(mf, frozen=frozen, mo_coeff=None if mo is None else mo(mf.mo_coeff))
    c.conv_tol, c.conv_tol_normt, c.max_cycle = 1e-12, 1e-9, 300
    c.kernel()
    assert c.converged
    return c


@pytest.fixture(scope='module')
def water():
    return ccsd(WATER, '6-31g', frozen=1)


@pytest.fixture(scope='module')
def fock_space():
    """exp(-T) H exp(T) of a C1-symmetric H4 as a 256 x 256 matrix (Jordan-Wigner)."""
    c = ccsd('H 0 0 0; H 0 .1 1.5; H .3 1.7 .2; H 1.4 2.1 1.6', 'sto-3g', unit='B')
    no, nv = c.t1.shape
    n = no + nv
    z, d, one = np.diag([1., -1.]), np.array([[0., 1.], [0., 0.]]), np.eye(2)
    a = [reduce(np.kron, [z]*p + [d] + [one]*(2*n-p-1)) for p in range(2*n)]
    e = [[sum(a[2*p+s].T @ a[2*q+s] for s in (0, 1)) for q in range(n)] for p in range(n)]
    mo = c._scf.mo_coeff
    h1 = mo.T @ c._scf.get_hcore() @ mo
    eri = ao2mo.restore(1, ao2mo.kernel(c.mol, mo), n)
    h, t = np.zeros_like(a[0]), np.zeros_like(a[0])
    for p, q in np.ndindex(n, n):
        h += h1[p, q] * e[p][q]
        for r, s in np.ndindex(n, n):
            h += .5 * eri[p, q, r, s] * (e[p][q] @ e[r][s] - (q == r) * e[p][s])
    for i, x in np.ndindex(no, nv):
        t += c.t1[i, x] * e[no+x][i]
        for j, y in np.ndindex(no, nv):
            t += .5 * c.t2[i, j, x, y] * e[no+x][i] @ e[no+y][j]
    ref = np.eye(4**n)[0]
    for i in reversed(range(2*no)):
        ref = a[i].T @ ref
    hbar = expm(-t) @ h @ expm(t)
    assert abs(ref @ hbar @ ref + c.mol.energy_nuc() - c.e_tot) < 1e-10
    return c, a, hbar, ref


def s_operators(a, hbar, ref, no, sector, act, energies):
    """(creator, annihilator) pairs of S from a dense spin-orbital EOM matrix."""
    occ, vir = range(2*no), range(2*no, len(a))
    if sector == 'IP':
        base = occ
        ops = [a[i] for i in occ]
        ops += [a[b].T @ a[j] @ a[i] for i, j in combinations(occ, 2) for b in vir]
    else:
        base = vir
        ops = [a[x].T for x in vir]
        ops += [a[x].T @ a[y].T @ a[j] for x, y in combinations(vir, 2) for j in occ]
    b = np.array([o @ ref for o in ops]).T
    w, v = np.linalg.eig(b.T @ hbar @ b - (ref @ hbar @ ref) * np.eye(len(ops)))
    sel = np.flatnonzero(np.min(abs(w[:, None] - energies), axis=1) < 1e-7)
    assert len(sel) == len(act)
    idx = [base.index(m) for m in act]
    v = (v[:, sel] @ np.linalg.inv(v[np.ix_(idx, sel)])).real
    v[idx] = 0
    return [(sum(x*o for x, o in zip(col, ops)), a[m].T if sector == 'IP' else a[m])
            for m, col in zip(act, v.T)]


def normal_exponential(terms, n):
    """{exp S} from {S^k} = sum_m creator_m {S^(k-1)} annihilator_m."""
    x = p = np.eye(n)
    for k in range(1, 20):
        p = sum(c @ p @ d for c, d in terms) / k
        x = x + p
        if abs(p).max() < 1e-14:
            return x
    raise AssertionError('normal-ordered exponential does not terminate')


@pytest.mark.parametrize('active', [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_explicit_second_transformation(fock_space, active):
    c, a, hbar, ref = fock_space
    no, nv = c.t1.shape
    m = steom.prepare(c, active=active, min_singles=0, conv_tol=1e-10)
    holes = list(range(2*(no-active[0]), 2*no))
    parts = list(range(2*no, 2*(no+active[1])))
    terms = s_operators(a, hbar, ref, no, 'IP', holes, m.ip.energies)
    terms += s_operators(a, hbar, ref, no, 'EA', parts, m.ea.energies)
    x = normal_exponential(terms, len(ref))
    g = np.linalg.inv(x) @ hbar @ x
    label = [(i, b) for i in range(2*no) for b in range(2*no, len(a))]
    s = np.array([a[b].T @ a[i] @ ref for i, b in label]).T
    e0 = (ref @ hbar @ ref) * np.eye(len(label))
    assert np.linalg.norm(s.T @ g @ ref) < 1e-9      # CCSD zeros survive
    # The active one-body elements of G to inactive orbitals and 2h1p vanish.
    q = a[holes[0]] @ ref
    e = q @ g @ q
    others = [a[i] @ ref for i in range(2*no) if i not in holes]
    others += [a[b].T @ a[j] @ a[i] @ ref for i, j in combinations(range(2*no), 2)
               for b in range(2*no, len(a))]
    assert np.isfinite(e) and max(abs(o @ g @ q) for o in others) < 1e-8
    pm = np.diag([float(i in holes and b in parts) for i, b in label])
    outer = np.eye(len(ref)) - s @ s.T
    reference = {'steom': s.T @ g @ s - e0,
                 'ih-fsmr': s.T @ hbar @ s - e0 + s.T @ hbar @ outer @ x @ s @ pm}
    for method, matrix in reference.items():
        w = np.sort(np.linalg.eigvals(matrix).real)
        one = m.solve(no*nv, method=method).energies
        three = m.solve(no*nv, triplet=True, method=method).energies
        assert np.max(abs(w - np.sort(np.r_[one, three, three, three]))) < 1e-9


def test_full_active_space(fock_space):
    m = steom.prepare(fock_space[0], active=(2, 2), min_singles=0, conv_tol=1e-10)
    for triplet in (False, True):
        r = m.solve(4, triplet=triplet)
        assert np.allclose(r.energies, m.solve(4, triplet=triplet, method='ih-fsmr').energies,
                           atol=1e-10, rtol=0)
        assert np.allclose(r.active_character, 1)


def test_invariance(water):
    rng = np.random.default_rng(1)
    m = steom.prepare(water, 4)
    ref = [m.solve(4, triplet=t, method=k) for t in (0, 1) for k in ('steom', 'ih-fsmr')]
    assert 0 < m.active_occ.shape[1] <= 4 and m.hole_occupations.sum() == pytest.approx(1)
    q = [x @ np.linalg.qr(rng.normal(size=(x.shape[1],)*2))[0]
         for x in (m.active_occ, m.active_vir)]
    signs = rng.choice([-1., 1.], len(water.mo_occ))
    flipped = ccsd(WATER, '6-31g', frozen=1, mo=lambda x: x * signs)
    for other in (steom.prepare(water, active=q), steom.prepare(flipped, 4)):
        for r, (t, k) in zip(ref, [(t, k) for t in (0, 1) for k in ('steom', 'ih-fsmr')]):
            x = other.solve(4, triplet=t, method=k)
            assert np.allclose(x.energies, r.energies, atol=1e-8, rtol=0)
            assert np.allclose(x.active_character, r.active_character, atol=1e-6)
    f = steom.oscillator_strengths(water, ref[0])
    assert np.allclose(f, steom.oscillator_strengths(flipped, other.solve(4)), atol=1e-6)
    assert not np.any(steom.oscillator_strengths(water, ref[2]))


def test_excluded_roots(water):
    m = steom.prepare(water, active=(4, 2))
    assert list(m.ip.used) == [True, True, True, False] and m.active_occ.shape[1] == 3
    again = steom.prepare(water, active=(m.active_occ, m.active_vir))
    assert np.allclose(m.solve(4).energies, again.solve(4).energies, atol=1e-8, rtol=0)
    kept = steom.prepare(water, active=(4, 2), exclusion='omit')
    assert kept.active_occ.shape[1] == 4
    # The two conventions differ slightly. Neither is the no-exclusion result.
    shift = abs(kept.solve(4).energies - m.solve(4).energies).max()
    assert 1e-8 < shift < 1e-3


def test_iterative_diagonalization(water, monkeypatch):
    m = steom.prepare(water, active=(3, 2))
    dense = m.solve(4)
    monkeypatch.setattr(steom, '_DENSE', 0)
    r = m.solve(4)
    assert np.allclose(r.energies, dense.energies, atol=1e-9, rtol=0)
    assert np.allclose(abs(np.einsum('nia,nia->n', r.vectors, dense.vectors)), 1, atol=1e-8)


def test_density_fitting():
    """The fitted path equals the exact one fed with the same fitted integrals."""
    c = ccsd(WATER, '6-31g', frozen=1, df=True)
    lo = c.with_df.ao2mo(c.mo_coeff[:, 1:], compact=False)
    from pyscf.cc import rccsd
    x = rccsd.RCCSD(c._scf, frozen=1)
    eris = rccsd._make_eris_incore(x, ao2mofn=lambda mo: lo)
    a = steom.prepare(c, active=(3, 2)).solve(4).energies
    b = steom.prepare(c, active=(3, 2), eris=eris).solve(4).energies
    assert np.allclose(a, b, atol=1e-9, rtol=0)


def test_size_intensity(water):
    ref = steom.prepare(water, active=(3, 2))
    # He lies 60 A away. Its orbitals are outside the frontier active space.
    far = ccsd(WATER + '; He 0 0 60', '6-31g', frozen=1)
    m = steom.prepare(far, active=(3, 2))
    for t in (False, True):
        for k in ('steom', 'ih-fsmr'):
            r = ref.solve(4, triplet=t, method=k)
            x = m.solve(4, triplet=t, method=k)
            assert np.allclose(x.energies, r.energies, atol=2e-7, rtol=0)


def test_charge_transfer_separability():
    """He 1s -> Be 2p tends to IP(He) + [E(Be-) - E(Be)] - 1/R."""
    err = []
    for r in (50., 100.):
        c = ccsd(f'Be 0 0 0; He 0 0 {r}', '6-31g', frozen=1, unit='B')
        m = steom.prepare(c, active=(2, 3))
        limit = m.ip.energies.max() + m.ea.energies.mean() - 1/r
        for method in ('steom', 'ih-fsmr'):
            x = m.solve(14, method=method)
            ct = np.sum(x.vectors[:, 0, :3]**2, axis=1) > .9      # He 1s is active MO 0
            assert ct.sum() == 3
            err.append(x.energies[ct] - limit)
    err = np.array(err).reshape(2, 2, 3)
    # The rest is the charge-quadrupole term of Be-, traceless and ~ 1/R^3.
    assert abs(err[1]).max() < 6e-6
    assert np.allclose(err[0] / err[1], 8, atol=.1)
    assert abs(err[1].mean(axis=1)).max() < 2e-8


def test_input_checks(water):
    for kw in (dict(active=(0, 1)), dict(active=(1,)), dict(active=(np.ones((4, 1)),)*2),
               dict(average='x'), dict(min_singles=1.), dict(exclusion='x'), dict(nroots=0),
               dict(conv_tol=0.)):
        with pytest.raises(ValueError):
            steom.prepare(water, **kw)
    m = steom.prepare(water, active=(1, 1))
    with pytest.raises(ValueError):
        m.solve(1, method='x')
    with pytest.raises(ValueError):
        m.solve(1000)
    with pytest.raises(RuntimeError):
        steom.prepare(cc.CCSD(water._scf))
    mol = gto.M(atom='O', spin=2, basis='sto-3g', verbose=0)
    with pytest.raises(NotImplementedError):
        steom.prepare(cc.CCSD(scf.UHF(mol).run()))
