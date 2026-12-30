"""Independent spin sums, native trace controls and empty-pair conservation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import df, gto, scf
from scipy.linalg import block_diag

from benchmarks.hfld_nev import ARCHIVE, NAMES, inputs, solve, summary
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.hfld_nev import _density, _frame, _project, _ump2, somo_fock, validate_reference


REF = json.loads(ARCHIVE.read_text())


def test_auxiliary_somo_denominator_and_sign():
    eps = np.array([.1, .3, .5])
    k = np.arange(16.).reshape(4, 4)
    k += k.T
    opt = dict(somo=True, diagonal=True, fia=None)
    for mode, f in (('paper', -.325), ('removal', .325)):
        s = SimpleNamespace(nev_somo=mode)
        fi = somo_fock(s, -.325, eps)
        d, energy = _density(k, eps, fi, None, None, None, **opt)
        den = 2*f - np.add.outer(eps, eps)
        t = k[:-1, :-1]/den
        np.testing.assert_allclose(d, t.T @ t, rtol=1e-14, atol=1e-11)
        assert energy == 0.
        assert s.nev_somo_gap == pytest.approx(np.min(abs(den)))
        assert s.nev_somo_positive == np.count_nonzero(den > 0.)
    s = SimpleNamespace(nev_somo='removal')
    with pytest.raises(ValueError, match='denominator'):
        _density(k, eps, somo_fock(s, -.5, eps), None, None, None, **opt)
    assert s.nev_somo_gap == 0.
    s.nev_somo = 'unrecognized'
    with pytest.raises(ValueError, match='nev_somo'):
        somo_fock(s, -.5, eps)


def test_somo_sign_control_preserves_physical_pair_spaces():
    name = 'water_oh_fixed'
    config = inputs(name)
    a = summary(*solve(*config, gpu=False))
    b = summary(*solve(*config, gpu=False, somo='removal'))
    assert (a['nev_somo'], b['nev_somo']) == ('paper', 'removal')
    assert (a['pp_rank'], b['pp_rank']) == (15, 19)
    assert (a['pp_positive'], b['pp_positive']) == (0, 6)
    assert .019 < b['pp_min_gap'] < .021
    assert abs(a['pp'] - REF[name]['pp']) > 2e-6
    assert abs(b['pp'] - REF[name]['pp']) < 1e-10
    for key in ('ii', 'ij', 'ip', 'pao', 'pno', 'zero'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0.)
    assert abs(a['energy']['weak'] - b['energy']['weak']) < 1e-12
    assert 1.e-8 < a['energy']['singles'] - b['energy']['singles'] < 2.e-8


def test_active_pair_couplings():
    rng = np.random.default_rng(351)
    k = rng.normal(size=(6, 6))
    fi, fj, pa, pb = -.51, -.48, -.59, .07
    fia, eps = rng.normal(size=5), np.linspace(.1, 2., 5)
    g = k[:-1, :-1]
    for somo in (False, True):
        d, e = _density(k, eps, fi, fj, pa, pb, diagonal=False, somo=somo, fia=fia)
        den = fi + (pa if somo else fj) - np.add.outer(eps, eps)
        singlet = (g+g.T)/np.sqrt(2)
        triplet = (g-g.T)*np.sqrt(1.5)
        if somo:
            sf = np.stack([np.zeros(5), k[-1, :-1]-fia])
            metric = np.array([[2., -1.], [-1., 2.]])
            coeff = np.linalg.solve(metric, sf/(fi-eps))
            ref = (singlet/den) @ (singlet/den).T + coeff.T @ metric @ coeff
            energy = .5*np.sum((singlet**2+triplet**2)/den) + np.sum(sf*coeff)
        else:
            s = (k[:-1, -1]+k[-1, :-1])/np.sqrt(2)
            t = (k[:-1, -1]-k[-1, :-1])*np.sqrt(1.5)
            da = fi+fj-pb-eps
            y = np.stack((s, t))/da
            ref = 2*sum((w/den) @ (w/den).T for w in (singlet, triplet)) + .25*y.T@y
            energy = np.sum((singlet**2+triplet**2)/den) + np.sum((s*s+t*t)/da)
        np.testing.assert_allclose(d, ref, rtol=0, atol=1e-13)
        assert abs(e-energy) < 1e-13

    # A pure triplet external coupling can give a finite ip energy with
    # zero ip NEV-PNO occupation. This pair must survive as a weak pair.
    k = np.zeros((6, 6))
    k[0, 2], k[2, 0] = 1., -1.
    d, e = _density(k, eps, fi, fj, pa, pb, diagonal=False, somo=True, fia=np.zeros(5))
    assert e < 0.
    assert _project(d, 1e-12)[0].shape[1] == 0
    assert _project(d, 0.)[0].shape[1] == 5
    with pytest.raises(ValueError, match='denominator'):
        _density(k, eps, eps[1], fj, pa, pb, diagonal=False, somo=True, fia=fia)


def test_diagonal_singles_spaces():
    # The auxiliary SOMO diagonal defines a T1 space and has no pp
    # correlation energy. Its operator uses the spin average f_p.
    a = np.random.default_rng(701).normal(size=(5, 4))
    k = a.T @ a
    eps = np.array([.3, .5, .9])
    pa, pb = -.55, .10
    for somo in (True, False):
        f = .5*(pa+pb) if somo else -.48
        d, energy = _density(k, eps, f, f, pa, pb, diagonal=True, somo=somo, fia=np.zeros(3))
        t = k[:3, :3]/(2*f-np.add.outer(eps, eps))
        v = k[:3, 3]/(2*f-pb-eps)
        ref = t.T @ t if somo else 2*t @ t.T + np.outer(v, v)
        np.testing.assert_allclose(d, ref, rtol=0, atol=1e-13)
        assert energy == 0.


def test_ump2_basis_and_order_invariance():
    rng = np.random.default_rng(894)
    k = rng.normal(size=(7, 7))
    u = np.linalg.qr(rng.normal(size=(6, 4)))[0]
    r = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    occ = ((-.3, -.2), (-.7, -.65))
    virt = (rng.random(6), rng.random(7))
    for somo in (True, False):
        e, w, _ = _ump2(k, occ, virt, u, somo=somo)
        for q, z, h, t in [(u@r, k, occ, somo), (np.eye(6), k, occ, somo)]:
            a, b, _ = _ump2(z, h, virt, q, somo=t)
            np.testing.assert_allclose(a, e, atol=2e-13, rtol=0)
            np.testing.assert_allclose(b, w if q.shape[1] == 4 else e, atol=2e-13, rtol=0)
        if not somo:
            a, b, _ = _ump2(k.T, occ[::-1], virt, u, somo=False)
            np.testing.assert_allclose(a, e, atol=2e-13, rtol=0)
            np.testing.assert_allclose(b, w, atol=2e-13, rtol=0)


def test_degenerate_virtual_frame_and_occupation_cluster():
    # The average cannot select a basis inside the first two orbitals.
    # The residual alpha splitting resolves their UMP2 denominators.
    f = np.diag([.2, .2, .45])
    a = np.array([[.01, .03, .02], [.03, -.04, .1], [.02, .1, .07]])
    rotation = np.linalg.qr(np.random.default_rng(452).normal(size=(3, 3)))[0]

    def frame(r):
        stub = SimpleNamespace(pao=[np.arange(3)], orb=SimpleNamespace(S_pao=np.eye(3)),
                               Fa_pao=r.T@(f+a)@r, Fb_pao=r.T@(f-a)@r)
        return _frame(stub, 0, {'S_CUT': 1e-10})

    x, eps, ea, eb = frame(np.eye(3))
    y, z, za, zb = frame(rotation)
    np.testing.assert_allclose([eps, ea, eb], [z, za, zb], atol=1e-13, rtol=0)
    np.testing.assert_allclose(abs(x.T@rotation@y), np.eye(3), atol=1e-13, rtol=0)
    u, _ = _project(np.diag([.3, .2, .2-1e-12]), .2)
    assert u.shape == (3, 3)


def _independent_full_ump2(s):
    """Direct RI inversion in the complete virtual MO basis, independent of PAO fitting."""
    o = s.nda
    lm = s.orb.C_lmo
    cv = s.C_ref[:, s.nd_all+1:]
    _, u = np.linalg.eigh(cv.T @ (s.Fa_ao+s.Fb_ao) @ cv)
    cv = cv @ u
    c = np.column_stack([cv, lm[:, o]])
    b = np.einsum('ijq,ix,ja->qxa', df.incore.aux_e2(s.mol, s.auxmol), lm, c, optimize=True)
    metric = np.linalg.inv(s.auxmol.intor('int2c2e'))
    oo = [np.diag(lm.T @ f @ lm) for f in (s.Fa_ao, s.Fb_ao)]
    vv = [np.diag(v.T @ f @ v) for v, f in ((cv, s.Fa_ao), (c, s.Fb_ao))]
    for (i, j), pair in s.nev_pairs.items():
        assert pair.strong
        p = s.pl.ij[i, j]
        q = cv.T @ s.orb.S @ s.orb.C_pao[:, s.pao[p]] @ s.Xpno[p]
        proj = [q @ q.T, block_diag(q @ q.T, 1.)]
        v = b[:, i].T @ metric @ b[:, j]
        result = np.zeros((2, 3))
        for a in (0, 1):
            for t in range(1 if j == o else 2):
                g = v[:len(vv[a]), :len(vv[t])]
                if a == t:
                    g = g - g.T
                den = oo[a][i]+oo[t][j]-np.add.outer(vv[a], vv[t])
                result[0, a+t] += np.sum(g*g/den)/(1+(a == t))
                result[1, a+t] += np.sum((proj[a] @ g @ proj[t])*g/den)/(1+(a == t))
        np.testing.assert_allclose(result, (pair.pao, pair.pno), atol=5e-13, rtol=0)


@pytest.mark.parametrize('name', ['nodo', 'heoh_normal', 'henh2_normal', 'weak', 'loose_all'])
def test_nev_native_and_zero_rank(name):
    s, energy = solve(*inputs(name), gpu=False)
    info = summary(s, energy)
    ref = REF[name]
    z = sum(info['zero'])
    for key in ('ij', 'ip', 'ii'):
        np.testing.assert_allclose(info[key], ref[key], rtol=0, atol=3e-7)
    assert abs(info['pp']-ref['pp']) < 5e-6
    np.testing.assert_allclose(info['pno'], ref['fine']['pno'], rtol=0, atol=2e-10)
    np.testing.assert_allclose(np.subtract(info['pao'], info['zero']), ref['fine']['pao'],
                               rtol=0, atol=2e-10)
    assert abs(energy['weak']-sum(p.weak for p in s.nev_pairs.values())) < 1e-13
    assert abs(energy['weak']-ref['energy']['weak']-z) < 1e-10
    assert abs(energy['dispersion']-ref['energy']['dispersion']-z) < 1e-7
    assert abs(energy['strong']-ref['energy']['strong']) < 2e-7
    assert abs(energy['singles']-ref['energy']['singles']) < 1e-7
    assert abs(s.e['ccsd']-energy['strong']-energy['weak']-energy['singles']) < 1e-10
    if name == 'nodo':
        _independent_full_ump2(s)
    if name == 'loose_all':
        assert len([p for p in s.nev_pairs.values() if not p.rank]) == 2
        assert -2.69e-5 < z < -2.68e-5
        assert abs(z + ref['crude']['pair_loss']) < 1e-10
        assert ref['fine']['pair_loss'] == 0.
    if name == 'weak':
        assert any(p.rank and not p.strong for p in s.nev_pairs.values())
        assert s.e['weak'] < -1e-4


@pytest.mark.parametrize('name', ['weak', 'loose_all', 'weakonly'])
def test_pair_dispersion_conservation(name):
    """Atomic, occupied and fragment sums retain fixed and empty weak pairs."""
    from electrolites import adld
    from electrolites.dlpno import led

    mf, groups, opts = inputs(name)
    s, energy = solve(mf, groups, opts, gpu=False)
    if s.fragment_plan.weak_only:
        strong = led.Excitations({}, np.zeros(len(groups)))
    else:
        with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
            strong = led._strong(s, mf.mol.intor_symmetric('int1e_r', comp=3))
    d = SimpleNamespace(solver=s, excitations=strong, weak=s.fragment_plan.weak_dispersion)
    a = adld.local(d)
    assert abs(a.energy - energy['dispersion']) < 1e-12
    np.testing.assert_allclose(a.fragments(groups), strong.dispersion + d.weak, atol=1e-12, rtol=0.)
    delta = a.details['orbital_energies'] - adld.local(d, weak=False).details['orbital_energies']
    expected = np.zeros(s.n)
    for pair in s.nev_pairs.values():
        expected[list(pair.occupied)] += .5 * pair.weak
    np.testing.assert_allclose(delta, expected, atol=1e-12, rtol=0.)


def test_nev_all_weak_and_invalid_inputs():
    mf, groups, opts = inputs('weakonly')
    s, energy = solve(mf, groups, opts, gpu=False)
    assert s.fragment_plan.weak_only
    assert all(not p.strong for p in s.nev_pairs.values())
    assert energy['strong'] == 0.
    assert energy['dispersion'] == pytest.approx(sum(sum(p.pao) for p in s.nev_pairs.values()),
                                                rel=0, abs=1e-12)
    assert abs(energy['dispersion']-sum(REF['water_oh_fixed']['fine']['pao'])) < 2e-10
    with pytest.raises(ValueError, match='pair-domain HFLD'):
        CPUUDLPNO(mf, reference='qro', hfld_nev=True, triples=None).kernel()
    with pytest.raises(ValueError, match='finite'):
        solve(mf, groups, dict(opts, T_CUT_PNO=np.nan), gpu=False)
    with pytest.raises(ValueError, match='occupation-only'):
        solve(mf, groups, dict(opts, T_CUT_TRACE=.9), gpu=False)


def test_inactive_storage_does_not_change_the_cc_energy(monkeypatch):
    from electrolites import hfld_nev

    mf, groups, opts = inputs('heoh_normal')
    _, first = solve(mf, groups, opts, gpu=False)
    original = hfld_nev._pair

    def full(s, p, *, gpu):
        x, pair, amplitudes = original(s, p, gpu=gpu)
        i, j = s.pl.pairs[p]
        if i != j and (pair is None or not pair.strong):
            x = _frame(s, p, s.fragment_plan.pair_options[p])[0]
        return x, pair, amplitudes

    monkeypatch.setattr(hfld_nev, '_pair', full)
    _, second = solve(mf, groups, opts, gpu=False)
    for key in first:
        assert abs(first[key]-second[key]) < 1e-10


@pytest.mark.parametrize('atoms,charge,spin,reason', [
    ('H 0 0 0; H 0 0 1', 1, 1, 'doubly occupied'),
    ('B 0 0 0; H 0 0 2', 3, 1, 'doubly occupied'),
    ('H 0 0 0; H 0 0 1', 0, 0, 'doublet'),
    ('H 0 0 0; H 0 0 1', 0, 2, 'doublet'),
])
def test_reference_rejection_before_pair_build(atoms, charge, spin, reason):
    mol = gto.M(atom=atoms, charge=charge, spin=spin, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol)
    with pytest.raises(ValueError, match=reason):
        solve(mf, [[0], [1]], dict(ORCA_COMPAT=True, LMP2_MODE='iterative',
                                   MIN_PNOS=1), gpu=False)


@pytest.mark.parametrize('occupations', [
    [2., 1., 0., 0.], [[1., 1., 0.], [1., 0., 0.]],
])
def test_reference_occupations(occupations):
    occ = np.array(occupations)
    obj = SimpleNamespace(mol=SimpleNamespace(nelec=(2, 1), spin=1), mo_occ=occ)
    validate_reference(obj, frozen_core=False)
    obj.mo_occ = occ[..., ::-1]
    if occ.ndim == 1:
        with pytest.raises(ValueError, match='order for ROHF'):
            validate_reference(obj, frozen_core=False)
    else:
        validate_reference(obj, frozen_core=False)
    obj.mo_occ = occ
    matrix = np.eye(occ.shape[-1])
    obj.mo_coeff = matrix * 1j if occ.ndim == 1 else (matrix, matrix * 1j)
    with pytest.raises(ValueError, match='real orbitals'):
        validate_reference(obj, frozen_core=False)
    obj.mo_coeff = None
    occ.flat[0] -= .5
    occ.flat[2] += .5
    with pytest.raises(ValueError, match='integral'):
        validate_reference(obj, frozen_core=False)


def test_native_two_pass_evidence():
    assert set(REF) == set(NAMES)
    base, mid, loose = [REF[k] for k in ('pno5', 'pno7', 'loose_all')]
    assert [len(v['ip']) for v in (base, mid, loose)] == [4, 3, 2]
    assert all(len(v['ij']) == 12 for v in (base, mid, loose))
    assert abs(sum(loose['crude']['pao'])-sum(base['fine']['pao'])) < 2e-10
    assert abs(sum(loose['fine']['pao'])-sum(loose['crude']['pao'])
               -loose['crude']['pair_loss']) < 3e-10
    assert REF['weakonly']['energy']['dispersion'] == 0.
