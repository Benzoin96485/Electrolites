"""Doublet NEV-PNOs, spin-projected CC equations and native sign controls."""
import json

import numpy as np
import pytest
from pyscf import cc, gto, scf

from benchmarks.dlpno_nev_doublet import CASES, deck
from benchmarks.dlpno_pair_ranks import DATA
from benchmarks.hfld_led import two_fragment_input
from electrolites.dlpno import led
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO


AUX = 'def2-svp-ri'
COMMON = dict(pno='tight', triples=None, auxbasis=AUX, cc_convention='nev_doublet',
              E_CONVERGENCE=1.e-12, R_CONVERGENCE=1.e-10, MAXITER=110)
FULL = dict(T_CUT_PAIRS=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0.,
            T_CUT_DO_UV=0., S_CUT=1.e-10)


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module')
def doublet():
    mol = gto.M(atom='H -.37 0 0; H .37 0 0; H .31 .45 2.1', spin=1,
                basis='def2-svp', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    assert mf.converged
    return mf


def test_scope_and_restarts(doublet, monkeypatch):
    with pytest.raises(ValueError, match='doublet'):
        CPUDLPNO(doublet, **COMMON)
    with pytest.raises(ValueError, match='Open-shell'):
        CPUUDLPNO(doublet, cc_convention='gross_unordered')
    with pytest.raises(ValueError, match='hfld_nev'):
        CPUUDLPNO(doublet, hfld_nev=True, **COMMON)
    with pytest.raises(ValueError, match='nev_somo'):
        CPUUDLPNO(doublet, nev_somo='removal')
    with pytest.raises(ValueError, match='nev_somo'):
        CPUUDLPNO(doublet, nev_somo='wrong', **COMMON)
    with pytest.raises(ValueError, match='LMP2_MODE'):
        CPUUDLPNO(doublet, LMP2_MODE='iterative', **COMMON)
    with pytest.raises(ValueError, match='ORCA_COMPAT'):
        CPUUDLPNO(doublet, ORCA_COMPAT=True, **COMMON)
    for bad in (True, -1., np.inf, np.nan, 1.1, 'invalid'):
        with pytest.raises(ValueError, match='cc_singles_scale'):
            CPUUDLPNO(doublet, cc_singles_scale=bad, **COMMON)
    a = CPUUDLPNO(doublet, **COMMON)
    with pytest.raises(NotImplementedError, match='gradients'):
        a.nuc_grad_method()
    a.stop_after = 'mp2'
    with pytest.raises(NotImplementedError, match='doublet CC'):
        a.kernel()
    a.stop_after = None
    with pytest.raises(NotImplementedError, match='standard RI'):
        CPUUDLPNO(doublet, integral_backend='local', **COMMON).kernel()
    with pytest.raises(NotImplementedError, match='T0'):
        CPUUDLPNO(doublet, **{**COMMON, 'triples': 't1'}).kernel()
    a.kernel()
    assert 'tot' in a.e
    monkeypatch.setenv('DLPNO_CC_AMP', 'unidentifiable')
    with pytest.raises(NotImplementedError, match='checkpoint'):
        a.kernel()
    assert not a.e and not a.nev_pairs and a.nev_spaces is None


@pytest.mark.parametrize('atoms, spin, error', [
    ('He 0 0 0', 0, 'doublet'), ('H 0 0 0', 1, 'active doubly'),
    ('N 0 0 0', 3, 'doublet')])
def test_reference(atoms, spin, error):
    mol = gto.M(atom=atoms, spin=spin, basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match=error):
        CPUUDLPNO(scf.ROHF(mol), **COMMON).kernel()


def _external(s, eri, i, j, spin):
    p = s.pl.ij[i, j]
    pao = s.orb.C_pao[:, s.pao[p]]
    c = (pao @ s.Xa[p] if spin == 0
         else np.column_stack((pao, s.orb.C_lmo[:, 1:])) @ s.Xb[p])
    return eri.mo_coeff[spin][:, 2-spin:].T @ s.orb.S @ c


def _canonical_amplitudes(s, eri):
    """Undo pair spin rotations into one common unrestricted MO basis."""
    nv = s.mol.nao-2
    t1 = np.zeros((2, nv)), np.zeros((1, nv+1))
    t2 = (np.zeros((2, 2, nv, nv)), np.zeros((2, 1, nv, nv+1)),
          np.zeros((1, 1, nv+1, nv+1)))
    for si, (i, spin) in enumerate(s.so):
        p = s.pl.ij[i, i]
        t1[spin][i] = _external(s, eri, i, i, spin) @ s.T1[si][s._vslice(p, spin)]
    for si, sj in s.sop:
        i, a = s.so[si]
        j, b = s.so[sj]
        if a > b:
            continue
        p = s.pl.ij[i, j]
        block = s.T2[si, sj][s._vslice(p, a), s._vslice(p, b)]
        t2[a+b][i, j] = _external(s, eri, i, j, a) @ block @ _external(s, eri, i, j, b).T
    return t1, t2


@pytest.mark.parametrize('cut', [0., 1.e-7])
@pytest.mark.parametrize('gpu', [False, True])
def test_independent_unrestricted_residual(doublet, cut, gpu):
    # In this geometry only the active DOMO diagonal loses doubles
    # directions. Singles and the physical ip doubles retain all PAOs.
    solver = CPUUDLPNO
    if gpu:
        _device()
        from electrolites.dlpno.uhf import UDLPNO
        solver = UDLPNO
    s = solver(doublet, T_CUT_PNO=cut, cc_singles_scale=0., **FULL, **COMMON)
    s.kernel()
    ref = cc.UCCSD(doublet.to_uhf()).density_fit(auxbasis=AUX)
    eri = ref.ao2mo()
    t1, t2 = _canonical_amplitudes(s, eri)
    assert abs(ref.energy(t1, t2, eri)-s.e['lccsd']) < 1.e-10
    q1, q2 = ref.update_amps(t1, t2, eri)
    for a, b in zip(t1, q1, strict=True):
        np.testing.assert_allclose(a, b, atol=3.e-9, rtol=0.)
    np.testing.assert_allclose(q2[0], t2[0], atol=3.e-9, rtol=0.)
    np.testing.assert_allclose(q2[1][1], t2[1][1], atol=3.e-9, rtol=0.)
    assert s.nev_pairs[0, 1].rank == 13
    assert s.nev_singles == {0: (13, 1.), 1: (13, 1.)}
    if not cut:
        assert not s.nev_spaces.blocks and abs(s.e['pno_trunc']) < 1.e-12
        ref.conv_tol = 1.e-12
        ref.kernel()
        assert ref.converged and abs(ref.e_corr-s.e['ccsd']) < 1.e-9
        return

    assert s.nev_pairs[0, 0].rank == 11
    a, b = s.nev_spaces.blocks[0, 2]
    assert abs(a.trace()-11) < 1.e-9 and abs(b.trace()-12) < 1.e-9
    u, v = [_external(s, eri, 0, 0, spin) for spin in (0, 1)]
    left, right = u @ a @ u.T, v @ b @ v.T
    np.testing.assert_allclose(left @ t2[1][0, 0] @ right, t2[1][0, 0], atol=1.e-10)
    # Undo the PySCF update denominator *before* projecting the residual.
    da, db = [e[0]-e[n:] for e, n in zip(eri.mo_energy, (2, 1), strict=True)]
    residual = (q2[1]-t2[1])[0, 0]*(da[:, None]+db)
    assert np.max(abs(residual)) > 5.e-4
    assert np.max(abs(left @ residual @ right)) < 3.e-9


@pytest.mark.parametrize('gpu', [False, True])
@pytest.mark.parametrize('cut, pair_cut', [(1.e-7, 0.), (1.e-7, 1.), (1., 0.)])
def test_weak_and_zero_rank_led(doublet, gpu, cut, pair_cut):
    opts = dict(COMMON, fragments=[[0, 1], [2]], T_CUT_PNO=cut, T_CUT_PAIRS=pair_cut,
                nev_somo='removal', T_CUT_DO_IJ=0., T_CUT_PRE=0.)
    if gpu:
        _device()
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        d = DLPNO_CCSD_T(doublet, led=True, led_localizer='boys_scdm', **opts)
        d.kernel()
        s, result = d.solver, d.led
        if not pair_cut and cut < 1.:
            mon = led.interaction(d, charges=[0, 0]).monomers
            assert mon[0].method[-1]['cc_convention'] == 'gross_unordered'
            assert mon[1].method[-1]['nev_somo'] == 'removal'
            assert mon[1].ccsd == 0.
    else:
        s = CPUUDLPNO(doublet, **opts)
        s.fragment_plan.led_requested = True
        s.kernel()
        result = led.decompose(s, led_localizer='boys_scdm')
    p = s.nev_pairs[0, 1]
    assert p.strong == (not pair_cut and cut < 1.)
    assert (p.rank == 0) == (cut == 1.)
    assert abs(s.e['lmp2']-sum(sum(v.pao) for v in s.nev_pairs.values())) < 1.e-11
    assert abs(s.e['sc_lmp2']-(0. if p.strong else sum(p.pao))) < 1.e-11
    assert abs(result.weak[0, 1]-p.weak) < 1.e-10
    if not p.strong:
        assert result.strong.dispersion[0, 1] == 0.
        assert sum(p.pao) < -1.e-5
    assert abs(result.e_tot-s.e['tot']) < 1.e-10


def test_somo_sign_only_changes_auxiliary_pair():
    mf, groups, _ = two_fragment_input('h2h', deck('h2h', 'tight'))
    opts = dict(COMMON, reference='qro', qro_fock='spin_blocks', fragments=groups)
    a = CPUUDLPNO(mf, **opts)
    b = CPUUDLPNO(mf, nev_somo='removal', **opts)
    a.kernel()
    b.kernel()
    assert a.nev_singles[1][0] == 12 and b.nev_singles[1][0] == 13
    assert abs(b.nev_pp[1]-.99999742809296) < 1.e-9
    assert abs(a.nev_pp[1]-b.nev_pp[1]) > 2.e-6
    assert a.nev_somo_gap > .7 and .03 < b.nev_somo_gap < .04
    for key in a.nev_pairs:
        x, y = a.nev_pairs[key], b.nev_pairs[key]
        np.testing.assert_allclose(x.pao, y.pao, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(x.pno, y.pno, atol=1.e-12, rtol=0.)
        assert x.rank == y.rank
    assert abs(a.e['lmp2']-b.e['lmp2']) < 1.e-12


def test_somo_archive():
    runs = json.loads((DATA/'dlpno_nev_orca7.json').read_text())
    assert runs.keys() == {f'{n}-{t}' for n, tags in CASES.items() for t in tags}
    assert sum(v['native']['spin_pairs'] for v in runs.values()) == 792
    for x in runs.values():
        a, b, ref = x['paper'], x['removal'], x['native']
        assert a['ranks'][:2] == ref['ranks'][:2]
        assert b['ranks'] == ref['ranks']
        for key in ('trace_pp', 'trace_p'):
            assert abs(b[key]-ref[key]) < 1.e-12
        for key in ('pao', 'pno'):
            np.testing.assert_allclose(a[key], b[key], atol=1.e-11, rtol=0.)
            np.testing.assert_allclose(a[key], ref[key], atol=4.e-10, rtol=0.)
        assert b['max_spin_pair_error'] < 1.3e-10
    # A trace is more discriminating than a rank match in both holdouts.
    for key in ('henh2-ps', 'lihe-tight'):
        x = runs[key]
        assert abs(x['paper']['trace_pp']-x['native']['trace_pp']) > 1.e-7


def test_doublet_projected_monomers():
    _device()
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
    mf, groups, _ = two_fragment_input('lihe', deck('lihe', 'tight'))
    d = DLPNO_CCSD_T(mf, fragments=groups, led=True, led_localizer='boys_scdm',
                     nev_somo='removal', qro_fock='spin_blocks', uhf_stability=None, **COMMON)
    d.kernel()
    interaction = led.interaction(d, charges=[0, 0])
    closed, radical = interaction.monomers
    assert closed.method[-1]['cc_convention'] == 'gross_unordered'
    assert 'nev_somo' not in closed.method[-1]
    assert radical.method[-1]['cc_convention'] == 'nev_doublet'
    assert radical.method[-1]['qro_fock'] == 'spin_blocks'
    assert radical.method[-1]['nev_somo'] == 'removal'
    assert abs(interaction.e_int-(d.e_tot-closed.energy-radical.energy)) < 1.e-9
    radical.method[-1]['nev_somo'] = 'paper'
    with pytest.raises(ValueError, match='requires matching'):
        led.interaction(d, monomers=[closed, radical])
