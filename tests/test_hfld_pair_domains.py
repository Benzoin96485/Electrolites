"""RHF pair-domain graph and independent ORCA 7 controls, without CUDA."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.hfld_pair_domains import CASES, DATA, run
from electrolites.dlpno.fragments import PairDomains, make_plan
from electrolites.dlpno.options import make_options
from electrolites.dlpno.setup import PairList


def test_orca_dispersion_ledger_and_localization_controls():
    controls = DATA['localization_control']
    assert controls['cases'].keys() == CASES.keys()
    for name, case in CASES.items():
        assert case['input'].count(controls['insert_after']) == 1
        # ORCA prints LD and each subsystem contribution to nine decimals.
        terms = case['strong_pairs'] + case['weak_pairs']
        assert abs(sum(terms) - case['dispersion']) <= (len(terms)+1)*5e-10
        for result in (case, controls['cases'][name]):
            assert abs(result['total'] - case['hf'] - result['dispersion']) < 5.1e-10
    repeats = DATA['nehe_repeats']
    assert {r['pairs'] for r in repeats} == {0, 1}
    for row in repeats:
        assert abs(row['total'] - CASES['nehe']['hf'] - row['dispersion']) < 5.1e-10


@pytest.mark.parametrize('sparse', [False, True])
def test_external_domain_is_local_to_an_edge(sparse):
    # 0-1-2 form a triangle. The edge 2-3 has no common neighbor even
    # though the complex contains more than two subsystems.
    mask = np.eye(4, dtype=bool)
    mask[:3, :3] = mask[2, 3] = mask[3, 2] = True
    pl = PairList(4, mask, sparse=sparse)
    s = SimpleNamespace(pl=pl, lmos=[pl.lmos(p) for p in range(len(pl))])
    edges = np.array([i != j for i, j in pl.pairs])
    graph = PairDomains.build(s, edges, np.zeros(len(pl)))
    expected = [i != j and max(i, j) < 3 for i, j in pl.pairs]
    np.testing.assert_array_equal(graph.external, expected)
    edges[[pl.ij[1, 0], pl.ij[0, 1]]] = False
    assert not PairDomains.build(s, edges, np.zeros(len(pl))).external.any()


def test_unordered_cutoffs_are_scoped_to_pair_domain_cc():
    opt = make_options(T_CUT_PAIRS=1e-4)
    p = make_plan(2, opt, {}, [[0], [1]], None, None)
    p.i, p.j = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    p.pair_options = [opt]*4
    half = .5*opt['T_CUT_PAIRS']
    pair = np.array([0., -np.nextafter(half, 0.), -np.nextafter(half, np.inf), 0.])
    p.lmo_fragments = np.arange(2)
    p.pair_terms = {'dipole': np.zeros((2, 2)), 'sc_lmp2': np.zeros((2, 2))}
    s = SimpleNamespace(pl=SimpleNamespace(ji=np.array([0, 2, 1, 3])),
                        doubles_mask=p.i != p.j, de_pno=np.zeros(4), opt=opt)
    p.restrict_doubles()
    p.classify(s, pair)
    np.testing.assert_array_equal(s.strong, p.i == p.j)
    assert p.pno_cuts(1, False)[0] == opt['T_CUT_PNO']
    p.restrict_doubles(strong_model='pair_domain')
    p.classify(s, pair)
    assert s.strong.all()
    assert p.pno_cuts(1, False)[0] == opt['T_CUT_PNO']/2
    assert p.pno_cuts(0, False)[0] == opt['T_CUT_PNO']/2
    assert p.pno_cuts(1, True)[0] == opt['T_CUT_PNO_MP2']
    with pytest.raises(ValueError, match='strong_model'):
        p.restrict_doubles(strong_model='unknown')
    with pytest.raises(NotImplementedError, match='iterative LMP2'):
        p.check_method(SimpleNamespace(opt={'LMP2_MODE': 'semicanonical'}), open_shell=True)


@pytest.mark.parametrize('name', ['he2', 'hydrogen', 'water'])
def test_orca_controls_keep_the_same_strong_solution(name):
    full = CASES[name+'_limit']
    semi = DATA['controls'][name+'_sc_limit']
    cc = DATA['controls'][name+'_cc_limit']
    assert 'UseFullLMP2Guess false' in semi['input']
    assert 'HFFragInter {1 1} {2 2}' in cc['input']
    assert abs(full['cc']['guess'] - semi['cc']['guess']) > 1e-6
    for row in (semi, cc):
        assert abs(full['cc']['strong'] - row['cc']['strong']) < 1e-8
        assert abs(full['dispersion'] - row['dispersion']) < 1e-8


@pytest.mark.parametrize('name', [
    'he2', 'hydrogen', 'trimer', 'two', 'he2_limit', 'hydrogen_limit',
    'he2_short_limit', 'hydrogen_short_limit', 'mix_limit', 'trimer_limit', 'two_limit',
])
def test_pair_domain_matches_orca_before_and_after_led(name):
    row = run(name)
    assert row['passed'], row
    assert abs(row['iter0']-row['orca_iter0']) < 1e-8
    assert abs(row['iter1']-row['orca_iter1']) < 1e-8
    if name == 'trimer':
        assert row['pno_counts'] == [10, 10, 13]
    if name in ('he2_limit', 'hydrogen_limit'):
        assert abs(row['singles_norm'] - CASES[name]['cc']['singles_norm']) < 1e-8


@pytest.mark.parametrize('name, pairs, external', [
    ('he3_limit', 3, 3), ('he3_grouped_limit', 2, 0),
    ('he3_one_weak_limit', 2, 0), ('he3_two_weak_limit', 1, 0), ('he4_limit', 6, 6),
])
def test_orca_helium_controls(name, pairs, external):
    row = run(name)
    assert row['pairs'] == row['orca_pairs'] == pairs
    assert row['external_pairs'] == external
    assert (row['orca_ext1_mean'] > 0) == bool(external)
    assert abs(row['errors']['strong']) < 1e-8
    # The separate LocTolLed control reduces sensitivity to incomplete
    # virtual localization. The original LD discrepancy stays in the report.
    assert abs(row['tight_led_errors']['ld']) < 1e-8


def test_water_limit_strong_energy_independently_of_ld():
    row = run('water_limit')
    assert row['pairs'] == 16 and row['external_pairs'] == 0
    assert abs(row['errors']['strong']) < 1e-8
    assert abs(row['iter1']-row['orca_iter1']) < 1e-8
