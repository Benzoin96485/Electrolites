"""Gross RI, unordered RHF pair decisions and independent singles PNOs."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.cc import dfccsd

from benchmarks.dlpno_fragment_gradient import differences, problem, solve
from benchmarks.dlpno_pair_ranks import DATA, compare, controls, deck, parse
from electrolites.dlpno import cc_spaces, led
from electrolites.dlpno.fragments import level_options
from electrolites.dlpno.reference_cpu import CPUDLPNO


AUX = 'def2-svp-ri'
CC = dict(cc_convention='gross_unordered', auxbasis=AUX,
          E_CONVERGENCE=1.e-12, R_CONVERGENCE=1.e-10, MAXITER=120)


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')


def test_scope():
    mf = SimpleNamespace(mol=SimpleNamespace(natm=2, verbose=0))
    with pytest.raises(ValueError, match='cc_convention'):
        CPUDLPNO(mf, cc_convention='gross')
    with pytest.raises(ValueError, match='ORCA_COMPAT'):
        CPUDLPNO(mf, ORCA_COMPAT=True, **CC)
    with pytest.raises(ValueError, match='mp2_convention'):
        CPUDLPNO(mf, mp2_convention='gross_unordered', **CC)
    with pytest.raises(ValueError, match='cc_singles_scale'):
        CPUDLPNO(mf, cc_singles_scale=.03)
    for bad in (True, -1., np.inf, np.nan, 'a'):
        with pytest.raises(ValueError, match='cc_singles_scale'):
            CPUDLPNO(mf, cc_singles_scale=bad, **CC)
        with pytest.raises(ValueError, match='T_CUT_PAIRS'):
            CPUDLPNO(mf, T_CUT_PAIRS=bad, **CC)
    with pytest.raises(ValueError, match='T_CUT_PNO'):
        CPUDLPNO(mf, fragments=[[0], [1]], pair_levels={(0, 1): dict(T_CUT_PNO=-1.)}, **CC)
    calc = CPUDLPNO(mf, triples=None, fragments=[[0], [1]], **CC)
    calc.stop_after = 'mp2'
    with pytest.raises(NotImplementedError, match='RHF CC'):
        calc.kernel()
    calc.stop_after = None
    calc.fragment_plan.restrict_doubles(strong_model='pair_domain')
    with pytest.raises(NotImplementedError, match='RHF CC'):
        calc.kernel()
    legacy = CPUDLPNO(mf, pno='tight')
    assert legacy.fragment_plan is None
    assert legacy.opt == level_options('tight', {}, 'default')
    assert legacy.opt['T_CUT_PNO_DIAG_SCALE'] == .03


def test_level_selection_and_unordered_threshold():
    mf = SimpleNamespace(mol=SimpleNamespace(natm=2, verbose=0))
    levels = {(0, 1): dict(pno='tight', T_CUT_PNO=8.e-8, T_CUT_MKN=4.e-4)}
    a = CPUDLPNO(mf, fragments=[[0], [1]], pair_levels=levels, **CC)
    plan = a.fragment_plan
    opts = plan.options[plan.levels[0, 1]]
    assert opts['T_CUT_MKN_PRE'] == pytest.approx(4.e-3)
    assert opts['T_CUT_PAIRS_MP2'] == 1.e-6
    assert a.opt['T_CUT_PAIRS'] == 1.e-4
    assert a.opt['T_CUT_PNO_DIAG_SCALE'] == 1.
    plan.i = np.array([0, 0, 1, 1])
    plan.j = np.array([0, 1, 0, 1])
    plan._reverse = np.array([0, 2, 1, 3])
    plan.pair_options = [a.opt, opts, opts, a.opt]
    assert plan.pno_cuts(1, False) == (4.e-8, 0., 0.)
    assert plan.pno_cuts(2) == (5.e-10, 0., 0.)
    crude = np.array([0., -4.9e-6, -4.9e-6, 0.])
    coupled = np.array([0., -5.1e-6, -5.1e-6, 0.])
    assert plan.select(crude, 'T_CUT_PAIRS_MP2').all()
    assert plan.select(coupled, 'T_CUT_PAIRS').tolist() == [True, False, False, True]
    assert plan.select(coupled, 'T_CUT_PAIRS_MP2').all()
    assert plan.select(coupled, 'T_CUT_PAIRS').all()


def test_non_nested_spaces():
    rng = np.random.default_rng(827)
    q = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    d, s = q[:, :5], q[:, 2:8]
    eps = np.linspace(-.1, 1.2, 10)
    u, e, a, b = cc_spaces._union(d, s, eps)
    assert len(e) == 8
    np.testing.assert_allclose(u @ a, d, atol=1.e-13)
    np.testing.assert_allclose(u @ b, s, atol=1.e-13)
    np.testing.assert_allclose((u.T*eps) @ u, np.diag(e), atol=1.e-13)
    with pytest.raises(ValueError, match='frame'):
        cc_spaces._union(d*1.01, s, eps)
    for noise, n in ((1.e-10, 5), (1.e-5, 6)):
        perturbed = d.copy()
        perturbed[:, -1] = np.cos(noise)*d[:, -1]+np.sin(noise)*q[:, 8]
        u, e, a, b = cc_spaces._union(d, perturbed, eps)
        assert len(e) == n
        np.testing.assert_allclose(u @ a, d, atol=1.e-14)
        np.testing.assert_allclose(u @ b, perturbed, atol=1.e-9)


@pytest.mark.parametrize('scale', [.03, 10.])
def test_independent_canonical_equations(scale):
    # A single occupied orbital, no RI domain or PAO screening. The full
    # PySCF update is an independent residual oracle in the canonical MOs.
    m = gto.M(atom='He 0 0 0; H 0 0 .9', charge=1, basis='def2-svp', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    cc = dfccsd.RCCSD(mf).density_fit(auxbasis=AUX)
    eri = cc.ao2mo()
    a = CPUDLPNO(mf, triples=None, cc_singles_scale=scale, T_CUT_PNO=1.e-4,
                 T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_UV=0., **CC)
    a.kernel()
    sp = a.cc_spaces
    assert sp.doubles_ranks == (5,)
    assert sp.singles_ranks == ((8,) if scale < 1 else (4,))
    v = mf.mo_coeff[:, 1:].T @ a.orb.S @ a.orb.C_pao[:, a.pao[0]] @ a.X[0]
    p = sp.singles.get(0, np.eye(v.shape[1]))
    q = sp.doubles.get(0, np.eye(v.shape[1]))
    t1 = (v @ a.T1[0])[None]
    t2 = (v @ a.T[0] @ v.T)[None, None]
    assert abs(cc.energy(t1, t2, eri)-a.e_lccsd) < 1.e-11
    r1, r2 = cc.update_amps(t1, t2, eri)
    den = eri.mo_energy[1:] - eri.mo_energy[0]
    r1 = (r1-t1)[0]*den
    r2 = (r2-t2)[0, 0]*(den[:, None]+den)
    assert np.max(abs(p @ v.T @ r1)) < 2.e-9
    assert np.max(abs(q @ v.T @ r2 @ v @ q)) < 2.e-9
    assert np.max(abs(r1)) > 1.e-4
    assert np.max(abs(r2)) > 1.e-2


def test_response_matches_independent_energies():
    m, opts = problem('ccsd')
    opts.update(cc_convention='gross_unordered')
    s = solve(m, opts, ccsd=True)
    g = s.nuc_grad_method().kernel([2])
    adj = s.nuc_grad_method(method='adjoint').kernel([2])
    np.testing.assert_allclose(g, adj, atol=2.e-8, rtol=0.)
    direction = np.zeros((m.natm, 3))
    direction[2, 0] = 1.
    for _, deriv, _ in differences(s, opts, direction, [2.e-4, 1.e-4]):
        assert abs(deriv-g[0, 0]) < 2.e-8


def test_native_pair_table_and_all_weak():
    raw = """
        2 OF 3 PAIRS ARE KEPT CCSD PAIRS
        1 OF 3 PAIRS ARE KEPT
Initial total correlation energy      -0.200000
Total Number of PNOs                    ...  3
Number of PNO amplitudes to be optimized ... 9
E(CORR)(strong-pairs)         ...   -0.210
E(CORR)(corrected)            ...   -0.213
sum of PNO error estimates for the kept pairs   ...  -0.002
    2   1  :  -0.200   -0.210   0.95    -0.01   -0.2   3
Dispersion (strong pairs)     -0.013
Dispersion (strong pairs)     -0.025
Dispersion (weak pairs)       -0.004
Decomposition of the inter-fragments strong pairs energies
    2   1  : -0.210 (100.00) -0.040 0.002 -0.072 -0.100
"""
    a = parse(raw)
    assert (a['initial_pairs'], a['pairs'], a['ranks']) == (2, 1, {'1,2': 3})
    assert a['ld'] == pytest.approx(-.038)
    assert a['interfragment']['1,2']['ld'] == pytest.approx(-.038)
    assert compare(a, a)['rank_mismatches'] == 0
    with pytest.raises(ValueError, match='rank'):
        parse(raw.replace('... 9', '... 8'))
    b = parse('0 OF 3 PAIRS ARE KEPT\nInitial total correlation energy   -0.00111'
              '\nInter-fragment dispersion   -0.00111\n')
    assert b['pairs'] == 0 and b['wd'] == -.00111


def test_guess_ledger_archive():
    record = json.loads((DATA/'dlpno_guess_orca7.json').read_text())
    assert record['input37'] == deck('water', 'i37')
    runs = {x['tag']: x for x in record['runs']}
    assert len(runs) == 24
    for tag, opts in controls('water', 'screen'):
        r = runs[tag]
        m, a = r['measured'], r['local']
        for d in (m, a):
            total = m['total'] if d is m else a['non_screened']
            assert abs(total-d['initial']-d['weak']-d['correction']) < 2.e-12
        assert m['screened'] == 0.
        extra = r['projected_extra'].values()
        for v in extra:
            assert abs(v['coarse']) < opts['T_CUT_PAIRS'] <= abs(v['full'])
        projection = sum(v['pno'] for v in extra)
        diff = m['total']-m['non_screened']
        assert abs(diff-projection) < 1.5e-10
        assert abs(diff-r['difference']) < 1.e-15
        assert abs(projection-r['reconstructed']) < 1.e-15
        assert abs(m['initial']-a['initial']-projection) < 7.e-10
    same = [runs[f'i{k}'] for k in (37, 40, 55)]
    assert [len(t['projected_extra']) for t in same] == [2, 1, 0]
    for label in ('ccsd', 'strong', 'ld', 'wd'):
        assert len({t[label] for t in same}) == 1


@pytest.mark.parametrize('gpu', [False, True])
def test_projected_subspaces_and_monomers(gpu):
    if gpu:
        _device()
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    m = gto.M(atom='He 0 0 0; He 0 0 2.1', basis='def2-svp', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-13)
    c = mf.mo_coeff[:, :2]
    cl = c @ np.linalg.eigh(c.T @ m.intor_symmetric('int1e_r', comp=3)[2] @ c)[1]
    kw = dict(CC, fragments=[[0], [1]], triples='t0', pno='tight',
              cc_singles_scale=.03, localizer='boys')
    host = CPUDLPNO(mf, c_lmo=cl, **kw)
    host.fragment_plan.led_requested = True
    host.kernel()
    s = host
    if gpu:
        calc = DLPNO_CCSD_T(mf, c_lmo=host.orb.C_lmo, led=True, **kw)
        calc.kernel()
        s = calc.solver
        for k, x in host.e.items():
            np.testing.assert_allclose(s.e[k], x, atol=1.e-10, rtol=0.)
        ref = led.decompose(host)
        np.testing.assert_allclose(calc.led.dispersion, ref.dispersion, atol=1.e-10, rtol=0.)
        interaction = led.interaction(calc, charges=[0, 0])
        for mon in interaction.monomers:
            assert mon.method[-1]['cc_convention'] == 'gross_unordered'
            assert mon.method[-1]['cc_singles_scale'] == .03
        with pytest.raises(NotImplementedError, match='singles'):
            calc.nuc_grad_method()
        with pytest.raises(NotImplementedError, match='RHF CC'):
            DLPNO_CCSD_T(mf.to_uhf(), **kw)
    sp = s.cc_spaces
    assert sp.doubles
    for i in range(s.n):
        p = s.pl.ij[i, i]
        x, _, _, t = s._K_pao(p)
        density = 2*t @ t.T
        w, u = np.linalg.eigh(density)
        mask = w >= 3.e-9
        assert sp.singles_ranks[i] == np.count_nonzero(mask)
        paos = s.pao[p]
        v = x.T @ s.orb.S_pao[np.ix_(paos, paos)] @ s.X[p]
        z = sp.singles.get(i, np.eye(v.shape[1]))
        np.testing.assert_allclose(v @ z @ v.T, u[:, mask] @ u[:, mask].T, atol=2.e-8)
        p2 = sp.doubles[p]
        np.testing.assert_allclose(p2 @ s.T[p] @ p2, s.T[p], atol=1.e-11)
    with pytest.raises(NotImplementedError, match='singles'):
        s.nuc_grad_method()
