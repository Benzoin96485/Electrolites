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


def s_operators(a, hbar, ref, no, sector, act, energies, core=None):
    """(creator, annihilator) pairs of S from a dense spin-orbital EOM matrix."""
    occ, vir = range(2*no), range(2*no, len(a))
    if sector == 'IP':
        base = occ
        ops = [a[i] for i in occ]
        ops += [a[b].T @ a[j] @ a[i] for i, j in combinations(occ, 2) for b in vir
                if core is None or i in core or j in core]
        if core is not None:
            base = core
            ops = [a[i] for i in core] + ops[len(occ):]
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


@pytest.mark.parametrize('active', [(1, 1), (2, 1), (1, 2)])
def test_densities_against_operators(fock_space, active):
    """Every element of the densities from dense operators of the full Fock space."""
    c, a, hbar, ref = fock_space
    no, nv = c.t1.shape
    n = no + nv
    m = steom.prepare(c, active=active, min_singles=0, conv_tol=1e-10)
    r = m.solve(3, conv_tol=1e-10)
    lv = steom._left_vectors(m, r, 'exact')
    assert np.allclose(np.einsum('kia,lia->kl', lv, r.vectors), np.eye(3), atol=1e-8)
    e = [[sum(a[2*p+s].T @ a[2*q+s] for s in (0, 1)) for q in range(n)] for p in range(n)]
    ov = list(np.ndindex(no, nv))
    t1 = sum(c.t1[i, x] * e[no+x][i] for i, x in ov)

    def doubles(x):
        return sum(.5 * x[i, j, y, z] * e[no+y][i] @ e[no+z][j] for i, y in ov for j, z in ov)

    t2 = doubles(c.t2)
    holes, parts = range(2*(no-active[0]), 2*no), range(2*no, 2*(no+active[1]))
    terms = s_operators(a, hbar, ref, no, 'IP', list(holes), m.ip.energies)
    terms += s_operators(a, hbar, ref, no, 'EA', list(parts), m.ea.energies)
    single = np.array([a[b].T @ a[i] @ ref for i in range(2*no) for b in range(2*no, 2*n)]).T
    x = normal_exponential(terms, len(ref)) @ single
    x = x @ np.linalg.inv(single.T @ x) @ single.T            # singles part stays C
    basis = np.array([e[no+y][i] @ ref for i, y in ov]).T / np.sqrt(2)
    low, up = expm(-t1 - t2), expm(t1 + t2)
    lam, lam2 = np.sqrt(2) * basis @ c.t1.ravel(), t2 @ ref
    for l2 in (False, True):
        d = steom.densities(m, r, l2=l2)
        for k in range(3):
            one, y = basis @ r.vectors[k].ravel(), basis @ lv[k].ravel()
            full = x @ one
            r0 = ref @ hbar @ full / r.energies[k]
            assert abs(r0 - d.ground_amplitude[k]) < 1e-8
            left2 = doubles(steom._doubles(m, lv[k], np)) @ ref
            for p, q in np.ndindex(n, n):
                o = e[p][q]
                bar = low @ o @ up
                zero = ref @ bar @ ref
                right = (ref @ bar @ full + lam @ bar @ full - (lam @ one) * zero
                         + r0 * (lam @ bar @ ref) + l2 * (lam2 @ o @ one))
                state = (y @ bar @ (full + r0 * ref) + l2 * (left2 @ o @ one)
                         - ref @ o @ ref)
                ground = zero + lam @ bar @ ref - ref @ o @ ref
                assert abs(right - d.right[k, p, q]) < 1e-8
                assert abs(y @ bar @ ref - d.left[k, p, q]) < 1e-8
                assert abs(state - d.state[k, p, q]) < 1e-8
                assert abs(ground - d.ground[p, q]) < 1e-8


@pytest.mark.parametrize('nvir', [1, 2])
def test_core_valence_against_matrices(fock_space, nvir):
    """Core-valence separation: every configuration keeps a hole in orbital 0."""
    c, a, hbar, ref = fock_space
    no, nv = c.t1.shape
    m = steom.prepare(c, core=0, active=(1, nvir), min_singles=0, conv_tol=1e-10)
    core, parts = [0, 1], list(range(2*no, 2*(no+nvir)))
    terms = s_operators(a, hbar, ref, no, 'IP', core, m.ip.energies, core)
    terms += s_operators(a, hbar, ref, no, 'EA', parts, m.ea.energies)
    x = normal_exponential(terms, len(ref))
    number = sum(a[i].T @ a[i] for i in core)
    pc = np.diag((np.diag(number) < 1.5).astype(float))       # at least one core hole
    for holes, valence in ((core, False), (range(2*no), True)):
        label = [(i, b) for i in holes for b in range(2*no, len(a))]
        s = np.array([a[b].T @ a[i] @ ref for i, b in label]).T
        if not valence:
            assert abs((np.eye(len(ref)) - pc) @ x @ s).max() < 1e-12
        # {exp S} never lowers the excitation level: P G P = X^-1 P Hbar {exp S} P.
        w, v = np.linalg.eig(np.linalg.solve(s.T @ x @ s, s.T @ hbar @ x @ s))
        weight = np.sum(abs((s.T @ x @ s @ v)[[i in core for i, _ in label]])**2, axis=0)
        weight = weight / np.sum(abs(s.T @ x @ s @ v)**2, axis=0)
        w = np.sort(w[np.argsort(-weight)[:4*nv]].real) - ref @ hbar @ ref
        one = m.solve(nv, valence=valence, conv_tol=1e-10)
        three = m.solve(nv, triplet=True, valence=valence, conv_tol=1e-10)
        assert np.max(abs(w - np.sort(np.r_[one.energies, np.repeat(three.energies, 3)]))) < 1e-9
        assert np.isfinite(steom.properties(m, one).oscillator).all()


def test_core_selection():
    c = ccsd(WATER, '6-31g')
    m = steom.prepare(c, 3, core=0)
    a, b = m.solve(3), m.solve(3, valence=True)
    assert np.all(abs(m.active_occ[1:]) < 1e-12) and len(m.ip.energies) == 1
    assert np.all(a.vectors[:, 1:] == 0) and np.all(a.energies > 19)
    assert np.all(abs(a.energies - b.energies) < 2e-3)
    p, q = steom.properties(m, a), steom.properties(m, b)
    assert np.allclose(p.oscillator, q.oscillator, rtol=.05, atol=1e-6)
    for kw in (dict(core=6), dict(core=()), dict(core=0, active=(2, 2)),
               dict(core=0, active=(np.eye(5)[:, 1:2], np.eye(8)[:, :2]))):
        with pytest.raises(ValueError):
            steom.prepare(c, **kw)
    with pytest.raises(ValueError):
        steom.prepare(c, active=(2, 2)).solve(2, valence=True)


def test_doubles_against_eom_ee(water):
    """EOM-EE-CCSD doubles as a fit to those of S(IP) and S(EA): both signs are positive."""
    from pyscf.cc import eom_rccsd
    m = steom.prepare(water, 3)
    c = m.solve(1).vectors[0]
    eom = eom_rccsd.EOMEESinglet(water)
    _, v = eom.kernel(nroots=2)
    r1, r2 = max((eom.vector_to_amplitudes(x) for x in v),
                 key=lambda x: abs(np.vdot(x[0], c)) / np.linalg.norm(x[0]))
    scale = np.sqrt(2) * np.vdot(r1, c)
    s, t = m._s, m._t
    m._s = s[0], 0 * s[1]
    part = steom._doubles(m, c, np)
    m._s, m._t = s, (t[0], 0 * t[1])
    hole = steom._doubles(m, c, np)
    m._t = t
    fit = np.linalg.lstsq(np.array([hole.ravel(), part.ravel()]).T, r2.ravel() / scale,
                          rcond=None)[0]
    print('coefficients of S(IP) and S(EA) doubles', fit)
    assert np.all(abs(fit - 1) < .3)


def test_properties(water):
    m = steom.prepare(water, active=(3, 2))
    r = m.solve(4)
    d = steom.densities(m, r)
    for g in (d.right, d.left, d.state, d.ground[None]):            # origin independence
        assert np.allclose(np.trace(g, axis1=1, axis2=2), 0, atol=1e-9)
    signs = np.where(np.arange(len(water.mo_occ)) % 3, 1., -1.)
    other = steom.prepare(ccsd(WATER, '6-31g', frozen=1, mo=lambda x: x * signs), active=(3, 2))
    p, q = steom.properties(m, r), steom.properties(other, other.solve(4))
    assert np.allclose(p.oscillator, q.oscillator, atol=1e-7)
    assert np.allclose(p.state_dipoles, q.state_dipoles, atol=1e-6)
    # All roots: the generalized inverse is the set of exact left vectors.
    every = m.solve(r.vectors[0].size)
    a = steom.properties(m, every, left='inverse')
    assert np.allclose(a.oscillator[:4], p.oscillator, atol=1e-8)
    assert np.all(p.oscillator > -1e-10)
    for bad in (m.solve(2, triplet=True), m.solve(2, method='ih-fsmr')):
        with pytest.raises(NotImplementedError):
            steom.densities(m, bad)
    with pytest.raises(ValueError):
        steom.densities(m, r, left='x')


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


def test_published_energies():
    """N2 and Ne of Nooijen and Bartlett (1997, Table X) and Meissner (1998, Tables I and IV).

    N2: cc-pVDZ, 2.068 bohr, 1s frozen, four active holes and two particles. Ne: cc-pVDZ with
    diffuse s (0.04) and p (0.03). The printed EOM-CCSD energies confirm geometry and basis.
    """
    def energies(c, n, k):
        m = steom.prepare(c, active=(4, k))
        return [m.solve(n, method=x).energies for x in ('steom', 'ih-fsmr')]
    n2 = ccsd('N 0 0 0; N 0 0 2.068', 'cc-pvdz', frozen=2, unit='B')
    a, b = energies(n2, 7, 2)
    assert np.allclose(27.2113961*a[[0, 2, 3, 5]], [9.446, 10.368, 10.833, 13.981], atol=1e-3)
    assert np.allclose(b[[0, 2, 3, 5]], [.3458, .3791, .3966, .5149], atol=1e-4)
    basis = gto.basis.load('cc-pvdz', 'Ne') + [[0, [.04, 1]], [1, [.03, 1]]]
    a, b = energies(ccsd('Ne 0 0 0', {'Ne': basis}), 13, 4)
    pick = [0, 3, 8, 11, 12]        # P, D, P, S, S
    assert np.allclose(a[pick], [.5939, .6606, .6620, .6711, 1.6143], atol=1e-4)
    assert np.allclose(b[pick], [.5936, .6603, .6616, .6704, 1.6139], atol=1e-4)


def test_degenerate_levels():
    """2p -> 3s of Ne: LAPACK returns tied levels as conjugate pairs. No vector may be lost."""
    basis = gto.basis.load('6-31g', 'Ne') + [[0, [.04, 1]]]
    m = steom.prepare(ccsd('Ne 0 0 0', {'Ne': basis}, frozen=1), active=(3, 1))
    for triplet in (False, True):
        r = m.solve(3, triplet=triplet)
        assert np.ptp(r.energies) < 1e-9
        assert np.linalg.svd(r.vectors.reshape(3, -1), compute_uv=False)[-1] > .1
    f = [steom.properties(m, m.solve(3), left=x).oscillator.sum() for x in ('exact', 'inverse')]
    assert f[0] > .01 and abs(f[0] - f[1]) < 1e-3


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
