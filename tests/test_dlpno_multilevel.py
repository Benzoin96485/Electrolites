"""Multi-level DLPNO. The host references use unbatched contractions."""
import numpy as np
import pytest
from pyscf import gto, scf

pytest.importorskip('cupy')
from electrolites.dlpno import led  # noqa: E402
from electrolites.dlpno.ref_rhf import RefDLPNO  # noqa: E402
from electrolites.dlpno.ref_uhf2 import RefUDLPNO2  # noqa: E402
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T  # noqa: E402
from electrolites.dlpno_mp2 import DLPNO_MP2  # noqa: E402

DIMER = 'O 0 0 0; H 0 0 .96; H .93 0 -.24; O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3'
MIXED = {(0, 0): 'loose', (0, 1): 'tight', (1, 1): 'very_tight'}
KW = dict(auxbasis='def2-svp-ri', E_CONVERGENCE=1e-9, R_CONVERGENCE=1e-8)


def molecule(spin):
    geom = DIMER.rsplit(';', 1)[0] if spin else DIMER
    mol = gto.M(atom=geom, spin=spin, basis='def2-svp', verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-12)
    assert mf.converged
    return mf, [range(3), range(3, mol.natm)]


def check_ledger(d):
    terms = d.fragment_energies
    assert abs(terms.e_corr-d.e_corr) < 1e-10
    assert abs(terms.e_tot-d.e_tot) < 1e-10
    np.testing.assert_allclose(terms.populations.sum(axis=0), 1., atol=1e-9, rtol=0.)
    for key, values in terms.pair_terms.items():
        assert abs(values.sum()-d.e[key]) < 1e-10, key
        assert not np.tril(values, -1).any()
    assert abs(sum(sum(t.values()) for t in terms.triple_terms.values())-d.e.get('t', 0.)) < 1e-10
    assert terms.singles == d.e.get('singles', 0.)
    return terms


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('method', ['mp2', 't1'])
def test_mixed_against_host(method, spin):
    mf, groups = molecule(spin)
    kw = dict(KW, fragments=groups, pair_levels=MIXED)
    if method == 'mp2':
        d = DLPNO_MP2(mf, **kw)
    else:
        kw.update(no_triples_fragments=[0], T_CUT_TRIPLES_WEAK=1e-6)
        d = DLPNO_CCSD_T(mf, triples=method, led=True, **kw)
    d.kernel()
    ledger = check_ledger(d)
    ref = (RefUDLPNO2 if spin else RefDLPNO)(
        mf, triples=d.triples, c_lmo=d.solver.orb.C_lmo, **kw)
    if method == 'mp2':
        ref.stop_after = 'mp2'
    ref.kernel()
    for key, expected in ref.e.items():
        assert abs(d.solver.e[key]-expected) < 1e-8, key
    for key, expected in ref.fragment_plan.pair_terms.items():
        np.testing.assert_allclose(ledger.pair_terms[key], expected, rtol=0, atol=1e-8)
    if method == 't1':
        for key, values in ledger.triple_terms.items():
            assert (0, 0, 0) not in values
            assert values == pytest.approx(ref.fragment_plan.triple_terms[key], abs=1e-8, rel=0.)
        assert (1, 1, 1) in ledger.triple_terms['t0_kept']
        assert any(len(set(k)) > 1 for k in ledger.triple_terms['t0_kept'])
        assert abs(d.e['t_screened']) > 0.
        # Resolve the unbatched host integrals and T1/T2 into the same
        # excitation classes, including open-shell Fock singles.
        expected = led.decompose(ref)
        for actual, target in ((d.led.reference.pairs, expected.reference.pairs),
                               (d.led.weak, expected.weak),
                               (d.led.strong.singles, expected.strong.singles),
                               (d.led.strong.pairs, expected.strong.pairs),
                               (d.led.dispersion, expected.dispersion)):
            np.testing.assert_allclose(actual, target, rtol=0., atol=1e-8)
        assert d.led.strong.terms == pytest.approx(expected.strong.terms, abs=1e-8, rel=0.)
        assert not hasattr(d.solver.fragment_plan, 'led_integrals')
        x = led.interaction(d, charges=[0, 0])
        assert x.monomers[0].triples == 0.
        assert abs(x.fp_led().total.sum()-x.e_int) < 1e-10


def test_pao_ri_and_pno_spaces(monkeypatch):
    mf, groups = molecule(0)
    d = DLPNO_MP2(mf, fragments=groups, pair_levels=MIXED, **KW)
    d.kernel()
    s = d.solver
    f = check_ledger(d).lmo_fragments
    by_level = {}
    for level in MIXED.values():
        u = DLPNO_MP2(mf, pno=level, c_lmo=s.orb.C_lmo, **KW)
        u.kernel()
        by_level[level] = u.solver
    # At the LMP2 stage each semicanonical PNO space is local to one
    # pair. The subsequent iterative amplitudes couple different pairs.
    ranks_differ = False
    for p, (i, j) in enumerate(s.pl.pairs):
        ref = by_level[MIXED[tuple(sorted((f[i], f[j])))]]
        q = ref.pl.ij[i, j]
        assert q >= 0
        for name in ('pao', 'riatoms', 'ribfs'):
            np.testing.assert_array_equal(getattr(s, name)[p], getattr(ref, name)[q])
        assert s.X[p].shape == ref.X[q].shape
        ranks_differ |= len({u.X[u.pl.ij[i, j]].shape[1] for u in by_level.values()}) > 1
    assert ranks_differ
    # Reverse fragment order and pair-key direction, and force sparse RI storage.
    monkeypatch.setenv('DLPNO_QIA_SPARSE', '1')
    monkeypatch.setenv('DLPNO_DF_SCREEN', '1')
    rev = DLPNO_MP2(mf, fragments=groups[::-1], c_lmo=s.orb.C_lmo,
                    pair_levels={(1-i, 1-j): v for (i, j), v in MIXED.items()}, **KW)
    rev.kernel()
    np.testing.assert_allclose(check_ledger(rev).pairs[::-1, ::-1].T,
                               d.fragment_energies.pairs, atol=1e-9, rtol=0.)


def test_distant_and_eliminated():
    mf, groups = molecule(0)
    for kw, term in [(dict(T_CUT_PRE=1., T_CUT_DO_IJ=1.), 'dipole'),
                     (dict(T_CUT_PAIRS_MP2=.1), 'sc_lmp2')]:
        d = DLPNO_MP2(mf, fragments=groups, pair_levels=MIXED, **kw, **KW)
        d.kernel()
        assert abs(check_ledger(d).pair_terms[term][0, 1]) > 1e-8
        hf = DLPNO_MP2(mf, fragments=groups, pair_levels={(0, 1): 'hf'}, **kw, **KW)
        hf.kernel()
        assert check_ledger(hf).pairs[0, 1] == 0.
    hf = DLPNO_MP2(mf, fragments=groups, pair_levels=dict.fromkeys(MIXED, 'hf'), **KW)
    assert hf.kernel() == mf.e_tot
    assert check_ledger(hf).e_corr == 0.


@pytest.mark.parametrize('spin', [0, 1])
def test_uniform_override_and_no_triples(spin):
    mf, groups = molecule(spin)
    ref = DLPNO_CCSD_T(mf, pno='loose', triples=None, **KW)
    ref.kernel()
    d = DLPNO_CCSD_T(mf, pno='tight', triples='t1', fragments=groups,
                     pair_levels=dict.fromkeys(MIXED, 'loose'), no_triples_fragments=[0, 1],
                     c_lmo=ref.solver.orb.C_lmo, **KW)
    d.kernel()
    for key, value in ref.e.items():
        assert abs(d.e[key]-value) < 1e-9, key
    assert abs(d.e['weak']) > 0.
    assert d.e['t'] == 0.
    assert not any(check_ledger(d).triple_terms.values())


def test_unsupported_combinations():
    mf, groups = molecule(1)
    assert DLPNO_CCSD_T(mf, triples=None, fragments=groups).nuc_grad_method().level == 'auto'
    with pytest.raises(NotImplementedError, match='gradients'):
        DLPNO_CCSD_T(mf, triples='t0', fragments=groups).nuc_grad_method(level='ccsd')
    with pytest.raises(ValueError, match='adjoint'):
        DLPNO_MP2(mf, fragments=groups).nuc_grad_method(method='direct')
    with pytest.raises(NotImplementedError, match='integral backend'):
        DLPNO_MP2(mf, fragments=groups, integral_backend='local')
    with pytest.raises(NotImplementedError, match='iterative'):
        DLPNO_MP2(mf, fragments=groups, ORCA_COMPAT=True).kernel()
    with pytest.raises(NotImplementedError, match='closed-shell'):
        DLPNO_MP2(mf, fragments=groups, pair_levels={(0, 0): 'hf'}).kernel()
    with pytest.raises(ValueError, match='requires a triples calculation'):
        DLPNO_MP2(mf, fragments=groups, no_triples_fragments=[0]).kernel()


def test_qro_uniform_doubles_and_global_singles():
    mf, groups = molecule(1)
    u = scf.UHF(mf.mol).run(conv_tol=1e-11)
    assert u.converged
    plain = DLPNO_MP2(u, uhf_stability=None, **KW)
    plain.kernel()
    kw = dict(KW, fragments=groups, c_lmo=plain.solver.orb.C_lmo, uhf_stability=None)
    with_singles = DLPNO_MP2(u, **kw)
    with_singles.kernel()
    doubles = DLPNO_MP2(u, singles=False, **kw)
    doubles.kernel()
    assert abs(check_ledger(with_singles).e_tot-plain.e_tot) < 1e-9
    assert abs(check_ledger(doubles).e_corr-plain.e['lmp2']) < 1e-9
    assert abs(plain.e['singles']) > 1e-6
    np.testing.assert_allclose(with_singles.fragment_energies.pairs,
                               doubles.fragment_energies.pairs, rtol=0., atol=1e-9)


def test_custom_pair_screen_and_domains(monkeypatch):
    mf, groups = molecule(0)
    monkeypatch.setenv('DLPNO_QIA_SPARSE', '1')
    monkeypatch.setenv('DLPNO_DF_SCREEN', '1')
    # Only the inter-fragment pairs are distant. The two intra-fragment
    # rules use the same preset but different local domain thresholds.
    rules = {(0, 1): dict(T_CUT_DO_IJ=1., T_CUT_PRE=1.),
             (0, 0): dict(T_CUT_MKN=0., T_CUT_DO=0., T_CUT_PNO_MP2=0.)}
    d = DLPNO_MP2(mf, fragments=groups, pair_levels=rules, **KW)
    d.kernel()
    t = check_ledger(d)
    assert abs(t.pair_terms['dipole'][0, 1]) > 1e-8
    assert t.pairs[0, 1] == t.pair_terms['dipole'][0, 1]
    assert not np.diag(t.pair_terms['dipole']).any()
    s = d.solver
    for p, (i, j) in enumerate(s.pl.pairs):
        assert t.lmo_fragments[i] == t.lmo_fragments[j]
        if t.lmo_fragments[i] == 0:
            assert len(s.pao[p]) == mf.mol.nao
            assert len(s.ribfs[p]) == s.auxmol.nao


def test_qro_cc_matches_explicit_quasi_restricted_determinant():
    from electrolites.dlpno.ref_uhf import qro

    mf, groups = molecule(1)
    u = scf.UHF(mf.mol).run(conv_tol=1e-11)
    assert u.converged
    kw = dict(KW, fragments=groups, pair_levels=MIXED, triples='t0')
    q = DLPNO_CCSD_T(u, uhf_stability=None, **kw)
    q.kernel()
    mf.mo_coeff, nd, ns = qro(u)
    np.testing.assert_array_equal(mf.mo_occ[:nd+ns], [2.]*nd + [1.]*ns)
    explicit = DLPNO_CCSD_T(mf, c_lmo=q.solver.orb.C_lmo, **kw)
    explicit.kernel()
    for key in q.e:
        assert abs(q.e[key]-explicit.e[key]) < 1e-8, key
    np.testing.assert_allclose(check_ledger(q).pairs, check_ledger(explicit).pairs,
                               atol=1e-8, rtol=0.)
