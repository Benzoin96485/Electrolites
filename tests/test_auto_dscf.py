"""Automatic Delta-SCF spectra: selection, state checks, purification, invariances, ORCA."""
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, fci, gto, scf
import pytest
from scipy.linalg import expm

from benchmarks.auto_dscf import DATA, run, table
from electrolites import auto_dscf as auto
from electrolites import nonorthogonal as no

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0.1 -0.7572 -0.4692'


def rhf(atom, basis, **kwargs):
    return scf.RHF(gto.M(atom=atom, basis=basis, verbose=0, **kwargs)).run(
        conv_tol=1e-13, conv_tol_grad=1e-9)


@pytest.fixture(scope='module')
def water():
    return rhf(WATER, '6-31g')


@pytest.fixture(scope='module')
def small():
    return rhf(WATER, 'sto-3g')


@pytest.fixture(scope='module')
def spectra(water):
    return {s: auto.spectrum(water, 4, scheme=s) for s in auto.SCHEMES}


# ------------------------------------------------------------------ selection
def levels(energy, nocc):
    energy = np.array(energy, dtype=float)
    occ = np.zeros_like(energy)
    if energy.ndim == 1:
        occ[:nocc] = 2
    else:
        for s, n in enumerate(nocc):
            occ[s, :n] = 1
    return SimpleNamespace(mo_energy=energy, mo_occ=occ)


CASES = [levels([-2., -1., -1., -.5, .5, .5, .9], 4),
         levels([-2., -1., -1.+3e-9, .5, .5-2e-9, .9], 3),
         levels([[-2., -1., -1., .5, .5], [-1.5, -1., .1, .5, .5]], (3, 2))]


@pytest.mark.parametrize('mf', CASES)
def test_selection_against_enumeration(mf):
    """Every possible limit, including those that cut a degenerate set."""
    e, occ = np.atleast_2d(mf.mo_energy), np.atleast_2d(mf.mo_occ)
    every = [(round(e[s, a]-e[s, i], 6), s, -i, a) for s, i, a in
             product(range(len(e)), range(e.shape[1]), range(e.shape[1]))
             if occ[s, i] and not occ[s, a]]
    every.sort()
    gaps = [x[0] for x in every]
    pairs = [(s, -i, a) for _, s, i, a in every]

    def key(rows):
        return [(r['spin'], *r['pair']) for r in rows]

    for n in range(1, len(every)+1):
        rows, cut = auto.configurations(mf, n)
        assert key(rows) == pairs[:n]
        assert cut == (n < len(every) and gaps[n] == gaps[n-1])
        rows, cut = auto.configurations(mf, n, complete=True)
        assert key(rows) == pairs[:sum(g <= gaps[n-1] for g in gaps)] and not cut
    for g in sorted(set(gaps)):
        for shift in (-1e-4, 1e-4):
            rows, cut = auto.configurations(mf, interval=(g+shift)*auto.HARTREE2EV)
            assert key(rows) == pairs[:sum(x < g+shift for x in gaps)] and not cut


def test_interval_inside_a_set():
    """The bound is strict, and a set that it splits is reported."""
    mf = CASES[1]
    rows, cut = auto.configurations(mf, interval=1.5*auto.HARTREE2EV)
    assert cut and all(r['gap'] < 1.5 for r in rows)
    whole, cut = auto.configurations(mf, interval=1.5*auto.HARTREE2EV, complete=True)
    assert not cut and len(whole) == 4 > len(rows)


# --------------------------------------------------------------- state checks
def energy_change(mf, state, kappa):
    """HF energy of one determinant after the rotation exp(kappa) of each spin."""
    s, dm = mf.get_ovlp(), []
    root = np.linalg.cholesky(s)
    for c, k in zip(state.orbitals[0], kappa):
        full = np.linalg.solve(root.T, np.linalg.qr(root.T @ c, mode='complete')[0])
        c = (full @ expm(k))[:, :c.shape[1]]
        dm.append(c @ c.T)
    return scf.UHF(mf.mol).energy_tot(np.array(dm))


def test_states_are_stationary_with_the_intended_occupation(water, spectra):
    rng = np.random.default_rng(1)
    s, n = water.get_ovlp(), water.mo_coeff.shape[1]
    for r in spectra['purified']['records']:
        assert r['status'] == 'accepted' and not r['changed'] and not r['triplet_changed']
        i, a = r['pair']
        occ = [p for p in range(5) if p != i]
        start = (np.array([*occ, a]), np.arange(5)), (np.array([*range(5), a]), np.array(occ))
        for state, sets, weight in zip((r['mixed'], r['triplet']), start,
                                       (r['weight'], r['triplet_weight'])):
            direct = np.prod([np.linalg.det(water.mo_coeff[:, p].T @ s @ c)
                              for p, c in zip(sets, state.orbitals[0])])
            assert weight == pytest.approx(direct**2, abs=1e-10) and weight > .8
            k = rng.normal(size=(2, n, n))
            k = k-k.transpose(0, 2, 1)
            first, second = ((energy_change(water, state, h*k)-energy_change(water, state, -h*k))
                             / (2*h) for h in (2e-4, 1e-4))
            assert abs(4*second-first)/3 < 3e-6


def test_collapse_and_other_states_are_reported(water, monkeypatch):
    solve = auto._host_dscf

    def aufbau(ref, mo, occ, **kwargs):
        new = np.array([np.arange(occ.shape[1]) < n for n in occ.sum(axis=1)], dtype=float)
        return solve(ref, mo, new, **kwargs)

    monkeypatch.setattr(auto, '_host_dscf', aufbau)
    # The Newton attempt finds the intended state.
    r = auto.spectrum(water, 1)['records'][0]
    assert r['status'] == 'accepted' and r['dominant'] == (4, 5)
    monkeypatch.setattr(auto, '_newton', lambda *args: None)
    r = auto.spectrum(water, 2)
    assert [x['status'] for x in r['records']] == ['collapsed']*2
    assert not r['states'] and len(r['lines']['energy']) == 0
    assert 'dropped: collapsed' in auto.format_table(r)

    def first(ref, mo, occ, **kwargs):
        new = np.zeros_like(occ)
        new[:, :5] = 1
        new[0 if occ[0].sum() == 5 else 1, 4], new[0, 5] = 0, 1
        return solve(ref, mo, new, **kwargs)

    monkeypatch.setattr(auto, '_host_dscf', first)
    with pytest.warns(UserWarning, match='another dominant'):
        r = auto.spectrum(water, pairs=[(3, 6), (4, 5)])
    assert [x['status'] for x in r['records']] == ['accepted', 'duplicate']
    assert r['records'][0]['changed'] and r['records'][0]['dominant'] == (4, 5)
    assert r['records'][1]['duplicate_of'] == 0


def test_unfinished_solutions_are_dropped(water):
    r = auto.spectrum(water, 1, max_cycle=1)
    assert not r['states'] and r['records'][0]['status'] == 'not converged'
    r = auto.spectrum(water, 1, stationary=1e-13)
    assert not r['states'] and r['records'][0]['status'] == 'not stationary'


def test_newton_reaches_the_same_saddle_point(water, spectra):
    r = spectra['purified']['records'][1]
    work = auto._Determinants(water, conv_tol=1e-10, conv_tol_grad=1e-8, max_cycle=30,
                              level_shift=0.)
    occ = work.occ.astype(float)
    occ[0, r['pair']] = 0, 1
    mf = auto._newton_dscf(work.ref.copy().reset(), work.mo, occ, 1e-8, 30)
    assert mf.converged
    assert mf.e_tot == pytest.approx(r['e_mixed'], abs=1e-9)
    assert auto._gradient_norm(mf) < 1e-8
    # The same for the singlet CSF.
    (i, a), ref = r['pair'], spectra['csf']['records'][1]
    order = [*(p for p in range(5) if p != i), i, a, *(p for p in range(5, 13) if p != a)]
    c = auto._csf_newton(water, '+-', water.mo_coeff[:, order], 4,
                         dict(conv_tol_grad=1e-7, max_cycle=30))
    state = auto._csf_state(water.mol, c, 4, 1, None)
    assert abs(no.pair_density(state, ref['singlet'])[0]) == pytest.approx(1., abs=1e-9)


# --------------------------------------------- purification, two determinants
def ci_vector(mf, state):
    """Expansion in the FCI determinants of the RHF orbitals through minors."""
    n, out = mf.mo_coeff.shape[1], 0.
    for coeff, orbitals in zip(state.coeff, state.orbitals):
        side = []
        for c in orbitals:
            x = mf.mo_coeff.T @ mf.get_ovlp() @ c
            rows = fci.cistring.gen_occslst(range(n), c.shape[1])
            side.append(np.array([np.linalg.det(x[r]) for r in rows]))
        out = out+coeff*np.outer(*side)
    return out


def expectation(mf, ci):
    h = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mf.mol, mf.mo_coeff)
    return fci.direct_spin1.energy(h, eri, ci, len(h), mf.mol.nelec)+mf.energy_nuc()


def dipole(mf, a, b):
    """Length and velocity elements of two CI vectors."""
    n = mf.mo_coeff.shape[1]
    dm = fci.direct_spin1.trans_rdm1(a, b, n, mf.mol.nelec)
    charge, xyz = mf.mol.atom_charges(), mf.mol.atom_coords()
    with mf.mol.with_common_origin(charge @ xyz/charge.sum()):
        r = np.einsum('pi,xpq,qj->xij', mf.mo_coeff, mf.mol.intor('int1e_r'), mf.mo_coeff)
    return -np.einsum('xij,ij->x', r, dm)


def test_purified_singlet_against_two_determinants(small):
    """Frozen orbitals: 2 E(mixed) - E(triplet) is the energy of the singlet.
    Relaxed orbitals: the strength follows from the explicit CI vectors."""
    i, a = 3, 5
    mo, u = np.array([small.mo_coeff]*2), scf.UHF(small.mol)
    occ = np.zeros((2, 2, 7))
    occ[:, :, :5] = 1
    occ[0, 0, i], occ[0, 0, a] = 0, 1
    occ[1, 1, i], occ[1, 0, a] = 0, 1
    mixed, triplet = (u.energy_tot(u.make_rdm1(mo, x)) for x in occ)
    state = no.singlet(no.from_orbitals(small.mol, mo, occ[0], mixed), triplet)
    assert state.energy == pytest.approx(expectation(small, ci_vector(small, state)), abs=1e-10)

    r = auto.spectrum(small, 3)
    zero = ci_vector(small, r['ground'])
    for k, state in enumerate(r['states']):
        rec = next(x for x in r['records'] if x.get('energy') == state.energy)
        ci = ci_vector(small, rec['mixed'])
        ci = (ci+ci.T)/np.linalg.norm(ci+ci.T)
        np.testing.assert_allclose(abs(np.vdot(ci, ci_vector(small, state))), 1., atol=1e-10)
        # Symmetric orthogonalization of the two states.
        o = np.vdot(zero, ci)
        raw = dipole(small, zero, ci)
        mean = (dipole(small, zero, zero)+dipole(small, ci, ci))/2
        d = (raw-o*mean)/(1-o*o)
        gap = 2*rec['e_mixed']-rec['e_triplet']-small.e_tot
        assert r['lines']['energy'][k] == pytest.approx(gap, abs=1e-12)
        assert r['lines']['f_length'][k] == pytest.approx(2/3*gap*d @ d, abs=1e-9)


def test_csf_is_the_expectation_value(small):
    r = auto.spectrum(small, 3, scheme='csf')
    assert [x['status'] for x in r['records']] == ['accepted']*3
    for state in r['states']:
        assert state.energy == pytest.approx(expectation(small, ci_vector(small, state)),
                                             abs=1e-9)
        assert no.matrices([state])['s2'][0, 0] == pytest.approx(0., abs=1e-10)


def test_partner_measure(small):
    """|<T|S_+|A>|^2 for arbitrary orbitals against the sum over spin flips."""
    rng = np.random.default_rng(2)
    s = small.get_ovlp()

    def orbitals(n):
        x = small.mo_coeff @ np.linalg.qr(rng.normal(size=(7, 7)))[0]
        return x[:, :n]

    a = no.State(small.mol, ((orbitals(5), orbitals(5)),), np.ones(1))
    t = no.State(small.mol, ((orbitals(6), orbitals(4)),), np.ones(1))
    (aa, ab), (ta, tb) = a.orbitals[0], t.orbitals[0]
    total = 0.
    for p in range(5):                     # the flipped beta electron of A
        alpha = np.linalg.det(ta.T @ s @ np.column_stack([aa, ab[:, p]]))
        beta = np.linalg.det(tb.T @ s @ np.delete(ab, p, axis=1))
        total += (-1)**p*alpha*beta
    assert auto._partner(a, t, s) == pytest.approx(total**2, abs=1e-12)


def test_triplet_amplitudes(small):
    r = auto.spectrum(small, 1)['records'][0]
    s, c, t = small.get_ovlp(), small.mo_coeff, r['triplet'].orbitals[0]
    look = auto._Analysis(small, no.from_scf(small), .9, 1e-5)
    found = auto._triplet_amplitudes(r['triplet'], look.orbitals, s)
    for i, a in product(range(5), range(2)):
        direct = (np.linalg.det(c[:, [*range(5), 5+a]].T @ s @ t[0])
                  * np.linalg.det(np.delete(c[:, :5], i, axis=1).T @ s @ t[1]))
        assert abs(found[i, a]) == pytest.approx(abs(direct), abs=1e-12)


# ---------------------------------------------------------------- invariances
def rotated(mf, *rotations):
    new = mf.copy()
    c = mf.mo_coeff.copy()
    for pair, angle in rotations:
        co, si = np.cos(angle), np.sin(angle)
        c[:, pair] = c[:, pair] @ np.array([[co, -si], [si, co]])
    new.mo_coeff = c
    return new


def test_orbital_signs(water, spectra):
    new = water.copy()
    new.mo_coeff = water.mo_coeff*np.random.default_rng(3).choice([-1, 1], 13)
    for scheme in ('purified', 'csf'):
        a, b = spectra[scheme], auto.spectrum(new, 4, scheme=scheme)
        for key in ('energy', 'f_length', 'f_velocity'):
            np.testing.assert_allclose(a['lines'][key], b['lines'][key], atol=2e-7)


def test_rotations_of_degenerate_orbitals(monkeypatch):
    """pi -> pi* of N2. The fixed orientation removes the dependence on the
    rotation that the SCF returned. Without it the solutions differ."""
    mf = auto._oriented(rhf('N 0 0 0; N 0 0 1.0977', 'sto-3g'), 1e-5)
    e = mf.mo_energy
    occ = [k for k in range(7) if np.sum(abs(e[:7]-e[k]) < 1e-5) == 2]
    vir = [k for k in range(7, 10) if np.sum(abs(e[7:]-e[k]) < 1e-5) == 2]
    assert len(occ) == len(vir) == 2
    pairs = [(i, a) for i in occ for a in vir]
    plain = auto.spectrum(mf, pairs=pairs)
    turned = rotated(mf, (occ, .4), (vir, -.9))
    again = auto.spectrum(turned, pairs=pairs)
    assert [r['status'] for r in again['records']] == [r['status'] for r in plain['records']]
    for key in ('e_mixed', 'e_triplet'):
        np.testing.assert_allclose(sorted(r[key] for r in again['records']),
                                   sorted(r[key] for r in plain['records']), atol=1e-8)
    # A common rotation is a symmetry of the molecule. Separate ones are not.
    common = auto.spectrum(rotated(mf, (occ, .4), (vir, .4)), pairs=pairs[:1], orient=False)
    first = [r['records'][0]['e_mixed'] for r in (plain, common)]
    assert any(abs(first[1]-r['e_mixed']) < 1e-7 for r in plain['records'])
    # Half way between two configurations the two determinants relax to different
    # ones. The triplet next to the mixed state is then found from its orbitals.
    half = rotated(mf, (vir, np.pi/4))
    record = auto.spectrum(half, pairs=pairs[:1], orient=False)['records'][0]
    assert record['degenerate'] and record['triplet_restarted'] and record['partner'] > .99
    assert min(abs(record['energy']-r['energy']) for r in plain['records']) < 1e-7
    monkeypatch.setattr(auto._Determinants, 'triplet_of', lambda self, *a: SimpleNamespace(
        converged=False))
    loose = auto.spectrum(half, pairs=pairs[:1], orient=False)
    assert loose['records'][0]['status'] == 'no triplet partner' and not loose['states']
    assert loose['records'][0]['partner'] == pytest.approx(.25, abs=.01)


# ----------------------------------------------------------- open shells, ORCA
def test_open_shell_ground_state():
    mol = gto.M(atom='N 0 0 0.1; H 0 0.8 -0.5; H 0 -0.8 -0.5', basis='6-31g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    r = auto.spectrum(mf, 4, scheme='mixed')
    assert {p[0] for p in r['pairs']} == {0, 1}
    assert [x['status'] for x in r['records']] == ['accepted']*4
    # The lowest state is the ground state of its symmetry: an aufbau SCF with
    # the other occupation finds it.
    spin, (i, a) = r['records'][0]['spin'], r['records'][0]['pair']
    occ = mf.mo_occ.copy()
    occ[spin, i], occ[spin, a] = 0, 1
    ref = scf.addons.mom_occ(scf.UHF(mol), mf.mo_coeff, occ).run(
        mf.make_rdm1(mf.mo_coeff, occ), conv_tol=1e-12)
    assert r['records'][0]['e_mixed'] == pytest.approx(ref.e_tot, abs=1e-8)


@pytest.mark.parametrize('name', ['water_hf', 'water_rohf'])
def test_orca_reference(name):
    row = json.loads(DATA.read_text())[name]
    _, result = run(row)
    rows = table(row, result)
    assert [list(e['pair']) for e in rows] == row['pairs']
    lines = {round(x[0], 3): x[1] for x in row['lines']}
    for e in rows:
        assert e['status'] == 'accepted'
        assert abs(e['energy']) < 1e-8 and abs(e['triplet']) < 1e-8
        assert min(abs(e['f_orca_rule']-f) for ev, f in lines.items()
                   if abs(ev-e['ev']) < 2e-3) < 1e-5


def test_unsupported_input(water):
    for kwargs in ({}, dict(nroots=2, interval=3.), dict(nroots=0), dict(nroots=1000)):
        with pytest.raises(ValueError, match='nroots'):
            auto.configurations(water, **kwargs)
    with pytest.raises(ValueError, match='scheme'):
        auto.spectrum(water, 1, scheme='other')
    with pytest.raises(ValueError, match='pair of the ground state'):
        auto.spectrum(water, pairs=[(5, 4)])
    u = scf.UHF(water.mol).run()
    with pytest.raises(ValueError, match='closed-shell'):
        auto.spectrum(u, 1)
    ro = scf.ROHF(gto.M(atom='O 0 0 0; H 0 0 1', spin=1, basis='sto-3g', verbose=0)).run()
    with pytest.raises(ValueError, match='restricted open-shell'):
        auto.spectrum(ro, 1, scheme='mixed')
    with pytest.raises(NotImplementedError, match='Hartree-Fock'):
        auto.spectrum(water.mol.RKS(xc='lda').run(), 1, scheme='csf')
    empty = auto.spectrum(water, interval=.1)
    assert empty['records'] == [] and len(empty['lines']['energy']) == 0
