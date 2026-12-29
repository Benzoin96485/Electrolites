"""Check explicit orbital selections with independent frozen spaces and FCI."""
from copy import copy
import json

import numpy as np
import pytest
from pyscf import fci, gto, scf

from benchmarks.dh_td import JFIT
from benchmarks.td_window_fci import NH2, determinants
from benchmarks.td_windows import DATA, WATER, cases, evaluate, reference, scans, WINDOWS
from electrolites import cis_d, dh_td

AUX = 'def2-svp-ri'


@pytest.fixture(scope='module', params=['r', 'u'])
def mf(request):
    rhf = request.param == 'r'
    m = gto.M(atom=WATER if rhf else NH2, basis='6-31g', spin=int(not rhf), verbose=0)
    return (scf.RHF(m) if rhf else scf.UHF(m)).run(conv_tol=1e-12, conv_tol_grad=1e-9)


def indices(mf):
    if not mf.mol.spin:
        return [4, 1, 2], [5, 9, 8, 7]
    return ([4, 2, 1], [1, 3]), ([5, 9, 8], [6, 7, 11, 4, 10])


def as_spin(x, uhf):
    return x if uhf else (x,)


def selection(td, solver='auto'):
    i, a = indices(td._scf)
    return cis_d.solve_window(td, occupied=i, virtual=a, solver=solver)


def independent_matrix(td, occ, vir, full):
    """Native PySCF with the complementary frozen index lists, then reorder."""
    unrestricted = bool(td.mol.spin)
    frozen, perm = [], []
    for i, a in zip(as_spin(occ, unrestricted), as_spin(vir, unrestricted)):
        kept = set(i) | set(a)
        frozen.append(sorted(set(range(td.mol.nao))-kept))
        pairs = [(p, q) for p in sorted(i) for q in sorted(a)]
        offset = len(perm)
        perm.extend(offset+pairs.index((p, q)) for p in i for q in a)
    frozen_td = copy(td)
    frozen_td.frozen = frozen if unrestricted else frozen[0]
    if full:
        perm = perm + [p+len(perm) for p in perm]
    matrix = frozen_td.gen_vind()[0](np.eye(len(perm))).T
    return matrix[np.ix_(perm, perm)]


def test_selected_projection_and_determinants(mf):
    occupied, virtual = indices(mf)
    dm = mf.make_rdm1().copy()
    for singlet in ([True, False] if not mf.mol.spin else [None]):
        td = mf.TDA().set(nstates=3, conv_tol=1e-10)
        if singlet is not None:
            td.singlet = singlet
        sol = selection(td)
        assert td.xy is None and td.frozen is None
        assert sol.solver_used == 'dense'
        a = independent_matrix(td, occupied, virtual, False)
        np.testing.assert_allclose(sol.gen_vind()[0](np.eye(len(a))), a.T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(sol.e, np.linalg.eigvalsh(a)[:3], atol=1e-12, rtol=0)
        result = cis_d.analyze(sol, auxbasis=AUX, block_size=1)
        assert result['ncore'] is None and result['occupied'] == sol.occupied
        assert result['virtual'] == sol.virtual and result['backend'] == 'cpu'
        for root in (0, 2):
            ref = determinants(sol, root, AUX)
            np.testing.assert_allclose(result['components'][root], ref, atol=1e-11, rtol=0)
        trial = selection(td, 'iterative')
        assert trial.solver_used == 'iterative'
        check = cis_d.analyze(trial, auxbasis=AUX)
        np.testing.assert_allclose(check['cis'], sol.e, atol=1e-10, rtol=0)
        np.testing.assert_allclose(check['components'], result['components'], atol=5e-10, rtol=0)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)


def test_permutation_and_frozen_limit(mf):
    uhf = bool(mf.mol.spin)
    td = mf.TDA().set(nstates=3, conv_tol=1e-9)
    occ = tuple(list(range(n-1, 0, -1)) for n in mf.mol.nelec)
    vir = tuple(list(range(mf.mol.nao-1, n-1, -1)) for n in mf.mol.nelec)
    sol = cis_d.solve_window(td, occupied=occ if uhf else occ[0],
                             virtual=vir if uhf else vir[0])
    a = cis_d.analyze(sol, auxbasis=AUX)
    b = cis_d.analyze(cis_d.solve_frozen(td, 1, solver='dense'), auxbasis=AUX)
    for key in ('cis', 'components', 'excitation')+(('s2',) if uhf else ()):
        np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
    if uhf:
        more = cis_d.solve_window(td, occupied=(None, [2, 3]), virtual=([7], None))
        assert more.occupied[0] == (0, 1, 2, 3, 4)
        assert more.virtual[1] == tuple(range(4, mf.mol.nao))


def test_s2_includes_inactive_opposite_spin():
    mol = gto.M(atom=NH2, basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    n, (na, nb) = mol.nao, mol.nelec
    ref = np.zeros(tuple(fci.cistring.num_strings(n, i) for i in mol.nelec))
    ref[0, 0] = 1.
    td = cis_d.solve_window(mf.TDA().set(nstates=3), occupied=([4, 2], [1, 3]),
                           virtual=([6], [4, 6]))
    states = cis_d.analyze(td, auxbasis=AUX)
    for root, ((xa, xb), _) in enumerate(td.xy):
        vec = np.zeros_like(ref)
        for line, i in zip(xa, td.occupied[0]):
            tmp = fci.addons.des_a(ref, n, mol.nelec, i)
            for v, a in zip(line, td.virtual[0]):
                vec += v*fci.addons.cre_a(tmp, n, (na-1, nb), a)
        for line, i in zip(xb, td.occupied[1]):
            tmp = fci.addons.des_b(ref, n, mol.nelec, i)
            for v, a in zip(line, td.virtual[1]):
                vec += v*fci.addons.cre_b(tmp, n, (na, nb-1), a)
        s2, _ = fci.spin_op.spin_square(vec, n, mol.nelec, mf.mo_coeff, mf.get_ovlp())
        assert abs(states['s2'][root]-s2) < 1e-12


@pytest.mark.parametrize('singlet', [True, False, None])
def test_full_response(singlet):
    u = singlet is None
    m = gto.M(atom=NH2 if u else WATER, spin=int(u), basis='6-31g', verbose=0)
    mf = dh_td.reference(m, 'B2PLYP')
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    td = mf.TDDFT().set(nstates=2, conv_tol=1e-9)
    if not u:
        td.singlet = singlet
    a, b = indices(mf)
    z = dh_td.solve_window(td, occupied=a, virtual=b)
    mat = independent_matrix(td, a, b, True)
    np.testing.assert_allclose(z.gen_vind()[0](np.eye(len(mat))), mat.T, atol=2e-11, rtol=0)
    roots = np.linalg.eigvals(mat)
    assert abs(roots.imag).max() < 1e-10
    np.testing.assert_allclose(z.e, np.sort(roots.real[roots.real > 0])[:2], atol=1e-11, rtol=0)
    it = dh_td.solve_window(td, occupied=a, virtual=b, solver='iterative')
    for proj in ['x', 'x+y']:
        opts = dict(auxbasis=AUX, projection=proj)
        analysis = dh_td.analyze(z, 'B2PLYP', **opts)
        assert not analysis['tda'] and analysis['ncore'] is None
        assert analysis['virtual'] == z.virtual and analysis['occupied'] == z.occupied
        check = dh_td.analyze(it, 'B2PLYP', **opts)
        ref = determinants(z, 0, AUX, nonunit=True, projection=proj)
        np.testing.assert_allclose(analysis['components'][0], ref, atol=1e-11, rtol=0)
        np.testing.assert_allclose(check['components'], analysis['components'], atol=3e-9, rtol=0)
    # Change the relative sign of Y without altering the X,Y metric.
    z.xy = [(x, tuple(-v for v in y) if u else -y) for x, y in z.xy]
    with pytest.raises(ValueError, match='residual'):
        dh_td.analyze(z, 'B2PLYP', auxbasis=AUX, projection='x')


@pytest.mark.parametrize('fit', [None, JFIT])
def test_range_separated_limit(fit):
    mol = gto.M(atom=NH2, spin=1, basis='sto-3g', verbose=0)
    mf = dh_td.reference(mol, 'WB2PLYP', jfit=fit)
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    td = mf.TDDFT().set(nstates=2, conv_tol=1e-9)
    opts = dict(auxbasis=AUX, doubles='coulomb' if fit else 'orca7-nori')
    win = dh_td.solve_window(td, occupied=([3, 4, 1, 2], [1, 3, 2]))
    old = dh_td.solve_frozen(td, 1, solver='dense')
    a, b = [dh_td.analyze(x, 'WB2PLYP', **opts) for x in (win, old)]
    for key in ('uncorrected', 'components', 'excitation'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-11, rtol=0)


def test_invalid_selection(mf):
    spin = bool(mf.mol.spin)
    td = mf.TDA().set(nstates=1)
    for arg, invalid in [('occupied', [[], [1, 1], [1.], [True, 2], [-1], [5], 1, [[1]]]),
                         ('virtual', [[1], [100], [6, 6], [7.1], [False]])]:
        for item in invalid:
            val = (item, None) if spin else item
            with pytest.raises(ValueError, match=arg):
                cis_d.solve_window(td, **{arg: val})
    if spin:
        with pytest.raises(ValueError, match='pair'):
            cis_d.solve_window(td, occupied=[2])
    with pytest.raises(ValueError, match='solver'):
        cis_d.solve_window(td, solver='unknown')
    with pytest.raises(ValueError, match='root count'):
        cis_d.solve_window(copy(td).set(nstates=1000))
    with pytest.raises(ValueError, match='fresh'):
        cis_d.solve_window(copy(td).set(frozen=1))
    with pytest.raises(ValueError, match='fresh'):
        cis_d.solve_window(selection(td))
    sol = selection(td)
    sol.e = sol.e + 1.e-3
    with pytest.raises(ValueError, match='residual'):
        cis_d.analyze(sol, auxbasis=AUX)
    with pytest.raises(RuntimeError, match='converge'):
        cis_d.solve_window(copy(td).set(max_cycle=1), solver='iterative')
    changed = copy(mf)
    changed.mo_occ = mf.mo_occ.copy()
    local = selection(changed.TDA().set(nstates=1))
    changed.mo_occ[...] = 0.
    with pytest.raises(ValueError, match='occupations'):
        local.gen_vind()


def test_archive():
    data = json.loads(DATA.read_text())
    assert data['version'] == 'ORCA 7.0.0'
    assert set(data['cases']) == {k for k, _ in cases()}
    for key, (name, tag, _, dcorr) in cases():
        row = data['cases'][key]
        failed = name == 'nh2' and tag == 'interior' and dcorr == 4
        assert ('aborted' in row) == failed
        if not failed:
            assert len(row['omega']) == (6 if name == 'water' else 3)
    assert len(data['scans']) == 64
    for key, (a, b), mode in scans():
        row = data['scans'][key]
        assert ('aborted' in row) == (mode == 4 and a[0] != b[0])


@pytest.mark.parametrize('name', ['nh2', 'water'])
def test_orca_hf(name):
    data = json.loads(DATA.read_text())['cases']
    mf = reference(name, True, False, 0)
    for tag, window in WINDOWS[name].items():
        raw, corrected, residual = evaluate(mf, window, 'hf', 'auto')
        assert max(residual) < 1e-10
        base = f'{name}-{tag}-hf-'
        np.testing.assert_allclose(raw, data[base+'0']['omega'], rtol=0, atol=2.e-8)
        if 'omega' in data[base+'4']:
            np.testing.assert_allclose(corrected, data[base+'4']['omega'], rtol=0, atol=2.e-7)



@pytest.mark.parametrize('tda', [True, False])
def test_restart_and_separate_sector(tda):
    """The lowest pole may have no overlap with any low-gap guess."""
    from types import SimpleNamespace
    from electrolites._doubles_window import _iterate

    n, m = 120, 100
    rng = np.random.default_rng(9804)
    gap = np.linspace(.6, 1.6, n)
    a = np.zeros((n, n))
    for block, start in ((slice(0, m), .48), (slice(m, n), .37)):
        nb = len(gap[block])
        q = np.linalg.qr(rng.standard_normal((nb, nb)))[0]
        a[block, block] = (q*np.linspace(start, 1.6, nb)) @ q.T
    b = np.diag(np.linspace(.005, .04, n))
    total = 0

    def act(rows):
        nonlocal total
        total += len(rows)
        if tda:
            return rows @ a
        x, y = np.hsplit(rows, 2)
        return np.hstack((x @ a + y @ b, -x @ b - y @ a))

    td = SimpleNamespace(nstates=4, max_cycle=200, conv_tol=1.e-10, lindep=1.e-20)
    w, x, y = _iterate(td, act, gap, tda, np)
    assert total > 64   # forces a restart
    z = x if tda else np.hstack((x, y))
    ref = np.linalg.eigvals(a if tda else np.block([[a, b], [-b, -a]]))
    assert max(abs(ref.imag)) < 1.e-10
    np.testing.assert_allclose(w, np.sort(ref.real[ref.real > 0])[:4], rtol=0, atol=1.e-10)
    assert np.linalg.norm(act(z)-w[:, None]*z, axis=1).max() < td.conv_tol


def test_single_pair_and_entire_space(mf):
    spin = bool(mf.mol.spin)
    td = mf.TDA().set(nstates=1, conv_tol=1.e-9)
    n = mf.mol.nelec[0]
    single = dict(occupied=([n-1], [n-2]), virtual=([n], [n-1])) if spin else dict(
        occupied=[n-1], virtual=[n])
    dense = cis_d.solve_window(td, **single)
    it = cis_d.solve_window(td, solver='iterative', **single)
    np.testing.assert_allclose(dense.e, it.e, atol=1e-11, rtol=0)
    a = cis_d.analyze(dense, auxbasis=AUX)
    np.testing.assert_allclose(a['components'][0, [0, 2]], 0, atol=1.e-12)
    all_pairs = cis_d.solve_window(td)
    td.kernel()
    b = cis_d.analyze(td, auxbasis=AUX)
    c = cis_d.analyze(all_pairs, auxbasis=AUX)
    np.testing.assert_allclose(b['excitation'], c['excitation'], atol=2.e-9, rtol=0)
