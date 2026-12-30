"""DLPNO-MP2-F12: canonical limits, truncated spaces
against ORCA, invariances and separated fragments (roadmap F02)."""
import json
import pathlib

import numpy as np
import pytest
from pyscf import df, gto, scf
from pyscf.data import elements

from electrolites import _f12
from electrolites.dlpno.led import _boys
from electrolites.dlpno.reference_cpu import CPUDLPNO
from electrolites.dlpno_f12 import DLPNOF12
from electrolites.mp2_f12 import MP2F12

DATA = pathlib.Path(__file__).parents[1] / 'benchmarks/data'
WATER = 'O 0 0 .1; H 0 .76 -.48; H .05 -.75 -.47'
CABS, AUX = '6-31g**', 'cc-pvdz-ri'
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0.,
            T_CUT_DO_IJ=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0., MIN_PNOS=10000,
            E_CONVERGENCE=1e-9, R_CONVERGENCE=1e-8, T_CUT_DO_UV=-1.)


def reference(atom, basis='6-31g'):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


def local(mf, method='mp2', aux=AUX, **kw):
    s = CPUDLPNO(mf, triples=None, auxbasis=aux, **dict(FULL, **kw))
    if method == 'mp2':
        s.stop_after = 'mp2'
    s.kernel()
    return s


def boys(mf):
    """Active orbitals at the maximum of the Boys functional."""
    core = int(elements.chemcore(mf.mol))
    c = mf.mo_coeff[:, core:mf.mol.nelectron // 2]
    return c @ _boys(np.einsum('xmn,mi,nj->xij', mf.mol.intor('int1e_r'), c, c), tol=1e-14)


def total(pt, key):
    return sum(p.get('weight', 1) * p[key] for p in pt.pairs)


@pytest.fixture(scope='module')
def water():
    return reference(WATER)


@pytest.fixture(scope='module')
def solvers(water):
    return (local(water),)


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_canonical_mp2(water, solvers, approximation):
    ref = MP2F12(water, CABS, AUX, frozen=1, approximation=approximation, fit='operator').run()
    f12 = DLPNOF12(solvers[0], CABS, approximation=approximation).run()
    assert f12.e_2v == pytest.approx(2 * total(ref, 'v'), abs=1e-10)
    assert f12.e_b == pytest.approx(total(ref, 'b'), abs=1e-10)
    xf = 0.
    for t in ref.pairs:
        _, _, i, j = t['pair']
        xf += t['weight'] * t['x'] * (water.mo_energy[1 + i] + water.mo_energy[1 + j])
    assert f12.e_xf == pytest.approx(xf, abs=1e-10)
    assert sum(f12.mp2_components.values()) == pytest.approx(f12.e_dlpno, abs=1e-13)
    assert f12.e_coupling == pytest.approx(total(ref, 'coupling'), abs=1e-10)
    assert f12.e_f12 == pytest.approx(ref.e_f12, abs=1e-10)
    assert f12.e_cabs == pytest.approx(ref.e_cabs, abs=1e-12)
    assert f12.e_tot == pytest.approx(ref.e_tot, abs=1e-10)
    # Direct linear equations for all occupied orbitals, core included,
    # in the full global virtual + CABS space. No semicanonicalization.
    sp = f12.space
    o, n = sp.nocc[0], sp.nobs
    f = sp.fock[0].copy()
    if approximation == 'D':
        f[n:, n:] += sp.k[0][n:, n:]
    lhs = np.kron(np.eye(o), f[o:, o:]) - np.kron(f[:o, :o], np.eye(len(f) - o))
    rhs = f[:o, o:].ravel()
    assert -2 * rhs @ np.linalg.solve(lhs, rhs) == pytest.approx(f12.e_cabs, abs=1e-12)


def test_cabs_nullspace_fallback(monkeypatch):
    # The occupied/virtual overlap has repeated singular values of one.
    import scipy.linalg
    svd = scipy.linalg.svd
    calls = []

    def fails_once(a, **kw):
        calls.append(kw.get('lapack_driver', 'gesdd'))
        if len(calls) == 1:
            raise np.linalg.LinAlgError('SVD did not converge')
        return svd(a, **kw)

    monkeypatch.setattr(scipy.linalg, 'svd', fails_once)
    b = np.random.default_rng(1).normal(size=(16, 10))
    s = b.T @ b
    c = np.linalg.inv(np.linalg.cholesky(s[:4, :4])).T
    x = _f12.cabs_orbitals(s, c)
    assert calls == ['gesdd', 'gesvd']
    np.testing.assert_allclose(x.T @ s @ x, np.eye(6), atol=1e-13)
    np.testing.assert_allclose(c.T @ s[:4] @ x, 0., atol=1e-13)


def test_relaxation_against_explicit_pair_jacobian():
    """A screened F12 pair remains in the response through Eq. (10)."""
    mf = reference('H 0 0 0; H 0 0 .77; H 1.8 .2 .08; H 1.6 -.09 .83', 'sto-3g')
    # Rotate away from the canonical basis so the off-diagonal couplings
    # between the four ordered pairs are nonzero.
    lmo = mf.mo_coeff[:, :2] @ np.array([[.8, .6], [-.6, .8]])
    s = local(mf, c_lmo=lmo)
    # Set just the F12 screen above DOI(0,1), keeping all MP2 pairs.
    s.opt['T_CUT_DO_IJ'] = 1.01 * s.doi_ij[0, 1] / 30
    f12 = DLPNOF12(s, CABS).build()
    assert len(s.pl) == 4 and len(f12.f12_pairs) == 2
    c = {p: f12._pair_terms(p)[1] for p in f12.f12_pairs}
    got = f12._relaxed(c)
    f = s.orb.F_lmo
    m = np.zeros((4, 4, 4, 4))
    for p, (i, j) in enumerate(s.pl.pairs):
        e = s.e_pno[p]
        m[p, :, p, :] = np.diag((e[:, None] + e - f[i, i] - f[j, j]).ravel())
        for q, (k, other) in enumerate(s.pl.pairs):
            if p == q or (j != other and i != k):
                continue
            val = f[i, k] if j == other else f[j, other]
            a = s.orb.C_pao[:, s.pao[p]] @ s.X[p]
            b = s.orb.C_pao[:, s.pao[q]] @ s.X[q]
            overlap = a.T @ s.orb.S @ b
            m[p, :, q, :] = -val * np.kron(overlap, overlap)

    def energy(k):
        t = np.linalg.solve(m.reshape(16, 16), -k.ravel()).reshape(k.shape)
        return (k * (2 * t - t.transpose(0, 2, 1))).sum(axis=(1, 2))

    delta = energy(np.array([k + c.get(p, 0.) for p, k in enumerate(s.K)])) - energy(np.array(s.K))
    assert abs(f12.relaxation[0, 1]) > 1e-10
    assert got == pytest.approx(delta.sum(), abs=1e-10)
    assert f12.relaxation[0, 1] == pytest.approx(delta[s.pl.ij[0, 1]] + delta[s.pl.ij[1, 0]],
                                                abs=1e-10)
    # Equality is retained. Only a strictly smaller DOI is screened.
    s.opt['T_CUT_DO_IJ'] = 1e-5
    s.doi_ij[0, 1] = s.doi_ij[1, 0] = 30 * 1e-5
    f12._domains()
    assert len(f12.f12_pairs) == 3


def test_any_occupied_orbitals(water, solvers):
    """The untruncated energy does not depend on the localization, which tests
    the orbital couplings in X and in the amplitudes."""
    c = solvers[0].orb.C_lmo
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(4, 4)))[0]
    ref = DLPNOF12(solvers[0], CABS).run()
    f12 = DLPNOF12(local(water, c_lmo=c @ q), CABS).run()
    assert abs(f12.pairs[0]['v'] - ref.pairs[0]['v']) > 1e-4
    assert f12.e_f12 == pytest.approx(ref.e_f12, abs=1e-9)


def test_no_geminal(solvers):
    f12 = DLPNOF12(solvers[0], CABS, geminal=([1.], [0.])).run()
    assert f12.e_f12 == pytest.approx(0, abs=1e-12)
    assert f12.e_corr == pytest.approx(solvers[0].e['corr'], abs=1e-12)


def test_solver_state_is_kept(solvers):
    s = solvers[0]
    before = s.K, s.T, s.e_lmp2, [k.copy() for k in s.K + s.T]
    first = DLPNOF12(s, CABS).run().e_f12
    assert s.K is before[0] and s.T is before[1] and s.e_lmp2 == before[2]
    assert all(np.array_equal(a, b) for a, b in zip(s.K + s.T, before[3]))
    assert DLPNOF12(s, CABS).run().e_f12 == pytest.approx(first, abs=1e-11)


def test_failed_iterations_do_not_replace_reference(solvers, monkeypatch):
    s = solvers[0]
    old = s.K, s.T, s.e_lmp2

    def fail(trial):
        assert trial.K is not s.K and trial.T is not s.T
        trial.T[0] = None
        trial.e_lmp2 = np.nan
        raise RuntimeError('forced failure')

    monkeypatch.setattr(type(s), 'lmp2_iterations', fail)
    with pytest.raises(RuntimeError, match='forced failure'):
        DLPNOF12(s, CABS).run()
    assert s.K is old[0] and s.T is old[1] and s.e_lmp2 == old[2]
    assert s.T[0] is not None


@pytest.mark.parametrize('cut', ['1e-6', '1e-8'])
def test_truncated_pnos_against_orca(cut):
    """ORCA's PNO density is twice the one used here."""
    data = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())
    basis = json.loads((DATA / 'mp2_f12_orca7.json').read_text())['basis']['D']
    mf = reference(data['cases']['h2o'], basis)
    s = local(mf, aux='cc-pvtz-ri', c_lmo=boys(mf), T_CUT_PNO_MP2=.5 * float(cut),
              MIN_PNOS=1, T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0., T_CUT_PNO_DIAG_SCALE=1.)
    for approximation in 'CD':
        e = data['mp2']['h2o'][approximation][cut]
        f12 = DLPNOF12(s, 'cc-pvdz-f12-optri', gamma=.9, approximation=approximation).run()
        assert s.de_pno_total == pytest.approx(e['pno'], abs=1e-10)
        assert s.e_lmp2 + f12.e_f12 == pytest.approx(e['mp2_f12'], abs=1e-8)
        assert f12.e_cabs == pytest.approx(e['cabs'], abs=1e-9)


def test_truncated_domains_and_atom_order():
    """Two water molecules with truncated domains, in two atom orders."""
    a = ['O 0 0 .1', 'H 0 .76 -.48', 'H .05 -.75 -.47', 'O 0 3.6 1.7', 'H 0 4.4 1.2', 'H .1 2.9 1.1']
    cuts = dict(T_CUT_PNO_MP2=1e-8, T_CUT_DO=2e-2, T_CUT_MKN=1e-2, T_CUT_DO_IJ=1e-4, MIN_PNOS=1,
                T_CUT_PRE=1e-6)
    out = []
    for order in (range(6), (4, 2, 0, 5, 3, 1)):
        mf = reference('; '.join(a[k] for k in order))
        s = local(mf, c_lmo=boys(mf), **cuts)
        out.append(DLPNOF12(s, CABS).run())
    f = out[0]
    assert len(f.pairs) < 36 and min(len(x) for x in f._cabs_atoms) < 6
    assert not f._occ_domain.all()
    s = f._dlpno
    assert f.pair_cut == cuts['T_CUT_DO_IJ'] * 30
    assert f.domain_cut == cuts['T_CUT_DO'] / 10
    assert set(f.domains) == {(i, j) for i, j in s.pl.pairs if i <= j
                              and (i == j or s.doi_ij[i, j] >= f.pair_cut)}
    for p in f.f12_pairs:
        i, j = s.pl.pairs[p]
        d = f.domains[i, j]
        atoms = s.bf_atom[np.maximum(s.doi_iu[i], s.doi_iu[j]) >= f.domain_cut]
        assert set(d['cabs_atoms']) == set(atoms)
        assert d['npno'] == s.X[p].shape[1] and d['nfit'] == len(s.ribfs[p])
        u, no, nv = f._pair_orbitals(p)
        np.testing.assert_allclose(u.T @ u, np.eye(u.shape[1]), atol=2e-9)
        np.testing.assert_array_equal(u[:f.space.nocc[0], no + nv:], 0.)
        # F + K in B resolves through this pair's primed index. Check
        # directly in the pair basis, separately from the global RI build.
        h, _ = f._dressed(u, i, j)
        for x in {i, j}:
            row = d['occupied'].index(f.space.ncore + x)
            expected = u @ (u.T @ f.space.h[0] @ u)[:, row]
            np.testing.assert_allclose(h[x], expected, atol=2e-11)
    assert abs(sum(f.relaxation.values()) - f.e_coupling) < 1e-14
    assert out[1].e_f12 == pytest.approx(f.e_f12, abs=2e-9)
    assert out[1].e_corr == pytest.approx(f.e_corr, abs=2e-9)
    exact = MP2F12(mf, CABS, AUX, frozen=2, approximation='D', fit='operator').run()
    assert f.e_corr == pytest.approx(exact.e_corr, abs=2e-3 * abs(exact.e_corr))


@pytest.mark.parametrize('method', ['mp2'])
def test_separated_molecules(method):
    """The distant pairs have no F12 part and the rest is additive."""
    h2, r = 'H 0 0 0; H 0 0 .75', '; H 0 50 0; H 0 50 .75'
    cuts = dict(T_CUT_DO=1e-2, T_CUT_MKN=1e-3, T_CUT_DO_IJ=1e-5, T_CUT_PRE=1e-12)
    out = []
    for atom in (h2, h2 + r):
        mf = reference(atom, '6-31g**')
        out.append(DLPNOF12(local(mf, method, c_lmo=boys(mf), **cuts), 'cc-pvdz').run())
    assert len(out[1].pairs) == 2
    assert out[1].e_f12 == pytest.approx(2 * out[0].e_f12, abs=2e-8)
    assert out[1].e_cabs == pytest.approx(2 * out[0].e_cabs, abs=1e-9)


def test_density_fitted_reference(water):
    mol = water.mol
    aux = df.make_auxmol(mol, 'def2-universal-jkfit')
    ri = _f12.ri_mol(mol, CABS)
    dm = water.make_rdm1() / 2
    h, k = _f12.ri_fock_df(ri, [dm, dm], aux, max_memory=2)
    eri = df.incore.aux_e2(ri, aux, 'int3c2e')
    fit = np.linalg.solve(aux.intor('int2c2e'), eri.reshape(-1, aux.nao).T).reshape(
        aux.nao, ri.nao, ri.nao)
    n = mol.nao
    j = np.einsum('mnk,k->mn', eri, 2 * np.einsum('kmn,mn->k', fit[:, :n, :n], dm))
    assert abs(h - scf.hf.get_hcore(ri) - j).max() < 1e-9
    ref = np.einsum('mlk,ls,kns->mn', eri[:, :n], dm, fit[:, :, :n], optimize=True)
    assert abs(k - ref).max() < 1e-9
    mf = scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)
    a = DLPNOF12(local(mf), CABS).run()
    b = DLPNOF12(local(water), CABS).run()
    assert a.fock_error < 1e-8
    assert 0 < abs(a.e_f12 - b.e_f12) < 1e-4


def test_errors(water, solvers):
    with pytest.raises(ValueError, match='run the DLPNO'):
        DLPNOF12(CPUDLPNO(water, auxbasis=AUX), CABS)
    with pytest.raises(ValueError, match='approximation'):
        DLPNOF12(solvers[0], CABS, approximation='B')
    with pytest.raises(ValueError, match='max_memory'):
        DLPNOF12(solvers[0], CABS, max_memory=0.)
    with pytest.raises(ValueError, match='cabs_tol'):
        DLPNOF12(solvers[0], CABS, cabs_tol=-1.)
    s = local(water, fragments=[[0], [1, 2]])
    with pytest.raises(NotImplementedError, match='fragment'):
        DLPNOF12(s, CABS)
    s = local(water, LMP2_MODE='semicanonical')
    with pytest.raises(NotImplementedError, match='iterated'):
        DLPNOF12(s, CABS)


@pytest.mark.parametrize('approximation, fitted', [('C', False), ('D', False), ('D', True)])
def test_gpu(water, approximation, fitted):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    from electrolites.dlpno_mp2 import DLPNO_MP2
    if fitted:
        water = scf.RHF(water.mol).density_fit(auxbasis='def2-universal-jkfit')
        water.run(conv_tol=1e-13, conv_tol_grad=1e-9)
    cuts = dict(FULL, T_CUT_PNO=1e-6, T_CUT_PNO_MP2=1e-7, MIN_PNOS=1)
    c = boys(water)
    ref = DLPNOF12(local(water, c_lmo=c, **cuts), CABS, approximation=approximation).run()
    solver = DLPNO_MP2(water.to_gpu(), auxbasis=AUX, c_lmo=c, triples=None, **cuts)
    solver.kernel()
    f12 = DLPNOF12(solver, CABS, approximation=approximation).run()
    assert f12.xp is cp
    for attr in ('e_2v', 'e_b', 'e_xf', 'e_coupling', 'e_cabs', 'e_f12', 'e_corr', 'e_tot'):
        assert getattr(f12, attr) == pytest.approx(getattr(ref, attr), abs=1e-8)


def test_native_components():
    """Catch a second subtraction of CABS or a mismatched LMP2 control."""
    record = json.loads((DATA / 'dlpno_f12_domains_orca7.json').read_text())['cases']
    prior = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())
    for name, groups in record.items():
        for key, rows in groups.items():
            for method in ('c', 'd'):
                if method not in rows:
                    continue
                control, row = rows['r'], rows[method]
                assert row['retained'] == control['retained']
                assert row['pairs'] == (10 if name == 'h2o' else 20)
                assert row['pno'] == pytest.approx(control['pno'], abs=1e-11)
                assert row['raw'] - control['raw'] - row['cabs'] == pytest.approx(
                    row['f12'], abs=2e-12)
                prev = prior['mp2'][name][method.upper()].get('TightPNO' if key == 'tight' else key)
                if prev:
                    assert row['raw'] - row['cabs'] == pytest.approx(prev['mp2_f12'], abs=2e-10)
                    assert row['pno'] == pytest.approx(prev['pno'], abs=2e-10)
