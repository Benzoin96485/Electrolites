"""DLPNO-MP2-F12 and DLPNO-CCSD(T)-F12: canonical limits, truncated spaces
against ORCA, invariances and separated fragments (roadmap F02)."""
import json
import pathlib

import numpy as np
import pytest
from pyscf import df, gto, scf
from pyscf.cc import dfccsd
from pyscf.data import elements

from electrolites import _f12
from electrolites.ccsd_f12 import CCSDF12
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
    return local(water), local(water, 'cc')


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_canonical_mp2(water, solvers, approximation):
    ref = MP2F12(water, CABS, AUX, frozen=1, approximation=approximation, fit='operator').run()
    f12 = DLPNOF12(solvers[0], CABS, approximation=approximation).run()
    assert total(f12, 'v') == pytest.approx(2 * total(ref, 'v'), abs=1e-10)
    assert f12.e_coupling == pytest.approx(total(ref, 'coupling'), abs=1e-10)
    assert f12.e_f12 == pytest.approx(ref.e_f12, abs=1e-10)
    assert f12.e_cabs == pytest.approx(ref.e_cabs, abs=1e-12)
    assert f12.e_tot == pytest.approx(ref.e_tot, abs=1e-10)


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_canonical_ccsd(water, solvers, approximation):
    mycc = dfccsd.RCCSD(water, frozen=1).density_fit(auxbasis=AUX)
    mycc.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    ref = CCSDF12(mycc, CABS, AUX, approximation=approximation, ladder='df').run()
    f12 = DLPNOF12(solvers[1], CABS, approximation=approximation).run()
    assert total(f12, 'singles') + total(f12, 'doubles') == pytest.approx(
        total(ref, 'ladder'), abs=3e-9)
    assert abs(total(f12, 'singles')) > 1e-5
    assert total(f12, 'coupling') == pytest.approx(total(ref, 'coupling'), abs=1e-9)
    assert f12.e_f12 == pytest.approx(ref.e_f12, abs=3e-9)
    assert f12.e_tot == pytest.approx(ref.e_tot, abs=4e-9)


def test_any_occupied_orbitals(water, solvers):
    """The untruncated energy does not depend on the localization, which tests
    the orbital couplings in X and in the amplitudes."""
    c = solvers[0].orb.C_lmo
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(4, 4)))[0]
    ref = DLPNOF12(solvers[0], CABS).run()
    f12 = DLPNOF12(local(water, c_lmo=c @ q), CABS).run()
    assert abs(f12.pairs[0]['v'] - ref.pairs[0]['v']) > 1e-4
    assert f12.e_f12 == pytest.approx(ref.e_f12, abs=1e-9)


@pytest.mark.parametrize('case', [0, 1])
def test_no_geminal(solvers, case):
    f12 = DLPNOF12(solvers[case], CABS, geminal=([1.], [0.])).run()
    assert f12.e_f12 == pytest.approx(0, abs=1e-12)
    assert f12.e_corr == pytest.approx(solvers[case].e['corr'], abs=1e-12)


def test_solver_state_is_kept(solvers):
    s = solvers[0]
    before = s.K, s.T, s.e_lmp2, [k.copy() for k in s.K]
    first = DLPNOF12(s, CABS).run().e_f12
    assert s.K is before[0] and s.T is before[1] and s.e_lmp2 == before[2]
    assert all(np.array_equal(a, b) for a, b in zip(s.K, before[3]))
    assert DLPNOF12(s, CABS).run().e_f12 == pytest.approx(first, abs=1e-11)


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
    assert out[1].e_f12 == pytest.approx(f.e_f12, abs=2e-9)
    assert out[1].e_corr == pytest.approx(f.e_corr, abs=2e-9)
    exact = MP2F12(mf, CABS, AUX, frozen=2, approximation='D', fit='operator').run()
    assert f.e_corr == pytest.approx(exact.e_corr, abs=2e-3 * abs(exact.e_corr))


@pytest.mark.parametrize('method', ['mp2', 'cc'])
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


def test_triples(water):
    s = CPUDLPNO(water, triples='t0', auxbasis=AUX, T_CUT_PAIRS=0.)
    s.kernel()
    a = DLPNOF12(s, CABS).run()
    b = DLPNOF12(s, CABS, scale_triples=True).run()
    assert a.e_t == s.e['t'] < 0
    assert b.e_t == pytest.approx(s.e['t'] * (1 + a.e_f12 / s.e['ccsd']), abs=1e-12)
    assert a.e_tot == pytest.approx(s.e['tot'] + a.e_f12 + a.e_cabs, abs=1e-11)


def test_errors(water, solvers):
    with pytest.raises(ValueError, match='run the DLPNO'):
        DLPNOF12(CPUDLPNO(water, auxbasis=AUX), CABS)
    with pytest.raises(ValueError, match='approximation'):
        DLPNOF12(solvers[0], CABS, approximation='B')
    s = local(water, fragments=[[0], [1, 2]])
    with pytest.raises(NotImplementedError, match='fragment'):
        DLPNOF12(s, CABS)
    s = local(water, LMP2_MODE='semicanonical')
    with pytest.raises(NotImplementedError, match='iterated'):
        DLPNOF12(s, CABS)


@pytest.mark.parametrize('method', ['mp2', 'cc'])
def test_gpu(water, method):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    from electrolites.dlpno_mp2 import DLPNO_MP2
    cuts = dict(FULL, T_CUT_PNO=1e-6, T_CUT_PNO_MP2=1e-7 if method == 'mp2' else 0., MIN_PNOS=1)
    c = boys(water)
    ref = DLPNOF12(local(water, method, c_lmo=c, **cuts), CABS).run()
    cls = DLPNO_MP2 if method == 'mp2' else DLPNO_CCSD_T
    solver = cls(water.to_gpu(), auxbasis=AUX, c_lmo=c, triples=None, **cuts)
    solver.kernel()
    f12 = DLPNOF12(solver, CABS).run()
    assert f12.xp is cp
    assert f12.e_f12 == pytest.approx(ref.e_f12, abs=1e-8)
    assert f12.e_corr == pytest.approx(ref.e_corr, abs=1e-8)
