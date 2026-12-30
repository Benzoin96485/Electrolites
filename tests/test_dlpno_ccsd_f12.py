"""Closed-shell CCSD(2)F12 controls independent of a CC-F12 driver."""
import json
import pathlib

import numpy as np
import pytest
from pyscf import df, gto, scf
from pyscf.cc import dfccsd

from electrolites.dlpno.reference_cpu import CPUDLPNO
from electrolites.dlpno_f12 import DLPNOF12
from electrolites.mp2_f12 import MP2F12

DATA = pathlib.Path(__file__).parents[1] / 'benchmarks/data'
AUX, CABS = 'cc-pvdz-ri', '6-31g**'
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0.,
            T_CUT_DO_IJ=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0., MIN_PNOS=10000,
            E_CONVERGENCE=1e-9, R_CONVERGENCE=1e-8, T_CUT_DO_UV=-1.)


def local(mf, triples=None, aux=AUX, **cuts):
    s = CPUDLPNO(mf, triples=triples, auxbasis=aux, **dict(FULL, **cuts))
    s.kernel()
    return s


def scf_ref(atom, basis='6-31g'):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


@pytest.fixture(scope='module')
def water():
    return scf_ref('O 0 0 .1; H 0 .76 -.48; H .05 -.75 -.47')


@pytest.fixture(scope='module')
def full(water):
    cc = dfccsd.RCCSD(water, frozen=1).density_fit(auxbasis=AUX)
    cc.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    assert cc.converged
    return cc, local(water)


def direct_terms(sp, cc):
    """Ordered spatial pairs in canonical MOs, explicit four-index tensor.

    Build V_pq for every OBS pair p,q before contracting singles/doubles,
    and form C from the projected RI product. No pair-local intermediates.
    """
    o, n, core = sp.nocc[0], sp.nobs, sp.ncore
    c = cc._scf.mo_coeff
    raw = df.incore.aux_e2(sp.mol, sp.aux, 'int3c2e')
    b = np.einsum('mnk,mp,nr->prk', raw, c, c, optimize=True).reshape(n*n, -1)
    eri = (b @ np.linalg.solve(sp.aux.intor('int2c2e'), b.T)).reshape((n,)*4)
    f = sp.fock[0]
    singles = doubles = coupling = 0.
    for i, j in np.ndindex(cc.t2.shape[:2]):
        x, y = i + core, j + core
        bare = sp.pair('f', i, j)
        w = (3 * bare + bare.T) / 8
        gf = sp.pair('gf', i, j)
        v = (3 * gf + gf.T) / 8 - np.einsum('prqs,rs->pq', eri, w[:n, :n])
        v = 2 * v - v.T
        singles += 2 * (cc.t1[i] @ v[o:, y] + cc.t1[j] @ v[x, o:])
        doubles += 2 * np.sum(cc.t2[i, j] * v[o:, o:])
        w[:n, :n] = 0.
        w[:o, :] = 0.
        w[:, :o] = 0.
        cab = (f @ w + w @ f)[o:n, o:n]
        coupling += 2 * np.sum(cc.t2[i, j] * (2 * cab - cab.T))
    return singles, doubles, coupling


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_canonical_cc(water, full, approximation):
    cc, s = full
    canonical = MP2F12(water, CABS, AUX, frozen=1, fit='operator', approximation=approximation).run()
    singles, doubles, coupling = direct_terms(canonical.space, cc)
    result = DLPNOF12(s, CABS, approximation=approximation).run()
    assert abs(singles) > 1e-5 and abs(doubles) > 1e-5 and abs(coupling) > 1e-5
    assert result.e_singles == pytest.approx(singles, abs=2e-9)
    assert result.e_doubles == pytest.approx(doubles, abs=2e-9)
    assert result.e_coupling == pytest.approx(coupling, abs=2e-9)
    uncoupled = canonical.e_f12 - sum(t['weight'] * t['coupling'] for t in canonical.pairs)
    expected = uncoupled + singles + doubles + coupling
    assert result.e_f12 == pytest.approx(expected, abs=3e-9)
    assert result.e_tot == pytest.approx(cc.e_tot + expected + canonical.e_cabs, abs=4e-9)


def test_vanishing_geminal_and_triples(water):
    s = local(water, triples='t0')
    original = [t.copy() for t in s.T1 + s.T]
    a = DLPNOF12(s, CABS).run()
    assert a.e_t == s.e['t'] < 0.
    assert a.e_tot == pytest.approx(s.e['tot'] + a.e_f12 + a.e_cabs, abs=1e-11)
    b = DLPNOF12(s, CABS, geminal=([1.], [0.])).run()
    assert b.e_f12 == pytest.approx(0., abs=1e-13)
    assert b.e_corr == pytest.approx(s.e['corr'], abs=1e-13)
    assert all(np.array_equal(t, r) for t, r in zip(s.T1 + s.T, original))


def test_weak_pairs_and_ladder_blocks(water):
    s = local(water, T_CUT_PAIRS=1., MIN_PNOS=1, T_CUT_PNO=1e-6)
    large = DLPNOF12(s, CABS).run()
    small = DLPNOF12(s, CABS, max_memory=.1).run()
    assert len(s.pl) > s.n
    assert set(large.domains) == {(i, i) for i in range(s.n)}
    assert small.e_doubles == pytest.approx(large.e_doubles, abs=2e-12)
    assert small.e_f12 == pytest.approx(large.e_f12, abs=2e-12)


def test_diagonal_pairs_and_separated_molecules():
    h2, far = 'H 0 0 0; H 0 0 .75', '; H 0 50 0; H 0 50 .75'
    out = []
    for atom in (h2, h2 + far):
        mf = scf_ref(atom, '6-31g**')
        s = local(mf, T_CUT_DO=1e-2, T_CUT_MKN=1e-3, T_CUT_DO_IJ=1e-5, T_CUT_PRE=1e-12)
        out.append(DLPNOF12(s, 'cc-pvdz').run())
    assert len(out[1].pairs) == 2
    assert abs(out[0].e_f12) > 1e-4
    assert out[1].e_f12 == pytest.approx(2 * out[0].e_f12, abs=2e-8)
    assert out[1].e_cabs == pytest.approx(2 * out[0].e_cabs, abs=1e-9)


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_gpu(water, approximation):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    cuts = dict(FULL, T_CUT_PNO=1e-6, MIN_PNOS=1)
    s = local(water, triples='t0', **cuts)
    ref = DLPNOF12(s, CABS, approximation=approximation).run()
    solver = DLPNO_CCSD_T(water.to_gpu(), triples='t0', auxbasis=AUX, c_lmo=s.orb.C_lmo, **cuts)
    solver.kernel()
    f12 = DLPNOF12(solver, CABS, approximation=approximation).run()
    assert f12.xp is cp
    for key in ('e_2v', 'e_b', 'e_xf', 'e_coupling', 'e_singles', 'e_doubles',
                'e_f12', 'e_cabs', 'e_t', 'e_corr', 'e_tot'):
        assert getattr(f12, key) == pytest.approx(getattr(ref, key), abs=1e-8)


def test_truncated_singles_in_diagonal_pair_spaces(water):
    """Embed every PNO pair back into the full OBS before contracting V.

    In particular, the external singles span the entire ii and jj spaces.
    Projecting them into the ij PNOs loses part of the matrix element.
    """
    s = local(water, LMP2_MODE='semicanonical', T_CUT_PNO=2e-4, MIN_PNOS=1,
              T_CUT_PNO_DIAG_SCALE=.02, T_CUT_TRACE=0., T_CUT_ENERGY=0.)
    result = DLPNOF12(s, CABS).run()
    sp = result.space
    o, n = sp.nocc[0], sp.nobs
    c = sp.coeff[0][:sp.mol.nao, :n]
    raw = df.incore.aux_e2(sp.mol, sp.aux, 'int3c2e')
    b = np.einsum('mnk,mp,nr->prk', raw, c, c, optimize=True).reshape(n*n, -1)
    eri = (b @ np.linalg.solve(sp.aux.intor('int2c2e'), b.T)).reshape((n,)*4)
    virtual = c[:, o:].T @ s.orb.S @ s.orb.C_pao
    pno = [virtual[:, pao] @ x for pao, x in zip(s.pao, s.X)]
    t1 = [pno[s.pl.ij[i, i]] @ s.T1[i] for i in range(s.n)]
    f = sp.fock[0]
    singles = projected = doubles = coupling = 0.
    for p, (i, j) in enumerate(s.pl.pairs):
        x, y = i + sp.ncore, j + sp.ncore
        pv = pno[p] @ pno[p].T
        q = np.eye(n)
        q[o:, o:] = pv
        t2 = pno[p] @ s.T[p] @ pno[p].T
        bare = sp.pair('f', i, j)
        w = (3 * bare + bare.T) / 8
        gf = sp.pair('gf', i, j)
        outside = q @ w[:n, :n] @ q
        v = (3 * gf + gf.T) / 8 - np.einsum('prqs,rs->pq', eri, outside)
        v = 2 * v - v.T
        singles += 2 * (t1[i] @ v[o:, y] + t1[j] @ v[x, o:])
        projected += 2 * (t1[i] @ pv @ v[o:, y] + t1[j] @ pv @ v[x, o:])
        doubles += 2 * np.sum(t2 * v[o:, o:])
        w[:n, :n] -= outside
        w[:o, :] = 0.
        w[:, :o] = 0.
        cab = (f @ w + w @ f)[o:n, o:n]
        coupling += 2 * np.sum(t2 * (2 * cab - cab.T))
    assert abs(singles - projected) > 1e-7
    assert result.e_singles == pytest.approx(singles, abs=1e-10)
    assert result.e_doubles == pytest.approx(doubles, abs=1e-10)
    assert result.e_coupling == pytest.approx(coupling, abs=1e-10)


def test_zero_cutoff_vs_orca_components():
    # Compare an independently rerunnable full-space calculation to the
    # printed CC, B-X_F, V, doubles and singles terms separately.
    data = json.loads((DATA / 'dlpno_ccsd_f12_orca7.json').read_text())
    atom = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())['cases']['h2o']
    basis = json.loads((DATA / 'mp2_f12_orca7.json').read_text())['basis']['D']
    mf = scf_ref(atom, basis)
    s = local(mf, aux='cc-pvtz-ri', LMP2_MODE='semicanonical')
    for approximation in 'CD':
        row = data['ccsd']['h2o'][approximation]['0']
        f = DLPNOF12(s, 'cc-pvdz-f12-optri', gamma=.9, approximation=approximation).run()
        assert f.e_dlpno == pytest.approx(row['ccsd'], abs=2e-7)
        assert f.e_b - f.e_xf == pytest.approx(row['b'], abs=1e-8)
        assert f.e_2v == pytest.approx(row['v'], abs=1e-8)
        assert f.e_coupling + f.e_doubles == pytest.approx(row['vd'] - row['v'], abs=2e-8)
        assert f.e_singles == pytest.approx(row['vt'] - row['vd'], abs=5e-8)
        assert f.e_f12 == pytest.approx(row['f12'], abs=6e-8)
