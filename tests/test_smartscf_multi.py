"""Energy selection across solver starts and independent density guesses."""
import json

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.smartscf import small_reference, tight
from benchmarks import smartscf_axis as axis
from benchmarks import smartscf_hard as hard
from electrolites import smartscf, trah


@pytest.mark.parametrize('kind', ['RHF', 'UHF', 'RKS', 'UKS'])
def test_common_guess_once_and_distinct_trial_records(kind, monkeypatch):
    mf = small_reference(kind)
    control = tight(small_reference(kind))
    seeds, records = [], []
    original = mf.get_init_guess

    def guess(*args, **kwargs):
        seeds.append(original(*args, **kwargs))
        return seeds[-1]

    monkeypatch.setattr(mf, 'get_init_guess', guess)
    seen = []
    kernel = smartscf.kernel

    def run(mf, dm0, **kwargs):
        seen.append(dm0)
        return kernel(mf, dm0=dm0, **kwargs)

    monkeypatch.setattr(smartscf, 'kernel', run)
    routes = (('ao', 'bfgs'), ('lean2ah', 'ah'))
    result = smartscf.multistart(mf, routes=routes, conv_tol_grad=1.e-8, callback=records.append)
    assert len(seeds) == 1 and len(seen) == 2
    assert not np.shares_memory(seen[0], seen[1])
    np.testing.assert_array_equal(seen[0], seen[1])
    assert result['converged'] and result['stable'] and result['verification']['stable']
    assert result['selected'] == np.argmin([r['e_tot'] for r in result['runs']])
    assert [(r['start'], r['method']) for r in result['runs']] == list(routes)
    assert {(row['start'], row['method']) for row in records} == set(routes)
    assert all(r['guess'] == 'initial' for r in records)
    assert all(t['stable'] and t['delta'] >= 0 for t in result['runs'])
    assert abs(mf.e_tot-control.e_tot) < 1.e-9 and mf.e_tot == result['e_tot']
    np.testing.assert_allclose(mf.make_rdm1(), control.make_rdm1(), rtol=0., atol=2.e-7)


def test_named_densities_restore_a_stable_solution_before_a_final_saddle():
    mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='6-31g', verbose=0)
    mf = scf.UHF(mol)
    closed = scf.RHF(mol).run(conv_tol=1.e-12)
    symmetric = np.stack([closed.make_rdm1()/2]*2)
    broken = np.zeros_like(symmetric)
    for s, i in enumerate(mol.aoslice_by_atom()[:, 2]):
        broken[s, i, i] = 1.
    guesses = {'broken': broken, 'symmetric': symmetric}
    routes = (('diis', 'bfgs'), ('ao', 'diis'), ('lean2ah', 'ah'))
    result = smartscf.multistart(mf, guesses=guesses, routes=routes, fallback=False, conv_tol_grad=1.e-8)
    assert result['selected'] < 3 and mf.converged
    assert mf.e_tot < closed.e_tot-.1 and abs(mf.energy_tot()-mf.e_tot) < 1.e-10
    assert all(t['guess'] == 'broken' and t['stable'] for t in result['runs'][:3])
    assert all(t['guess'] == 'symmetric' and t['status'] == 'unstable' and t['delta'] is None
               for t in result['runs'][3:])
    failed = smartscf.multistart(mf, dm0=symmetric, routes=routes, fallback=False)
    assert failed['status'] == 'no_stable_solution' and failed['selected'] is None
    assert failed['e_tot'] is None and not mf.converged


def test_two_converged_densities_can_be_ranked_without_a_fallback():
    spec = hard.CASES['n2']
    mf = hard.build(spec, False)
    seed = hard.guess(spec, False)
    first = trah.kernel(mf, dm0=seed.copy(), conv_tol_grad=1.e-7)
    trah_dm = mf.make_rdm1()
    second = smartscf.kernel(mf, dm0=seed.copy(), start='lean2ah', method='ah', conv_tol_grad=1.e-7)
    local_dm = mf.make_rdm1()
    assert first['stable'] and second['stable']
    result = smartscf.multistart(mf, guesses={'local': local_dm, 'trah': trah_dm},
                                 routes=[('diis', 'diis')], fallback=False)
    assert all(t['stable'] for t in result['runs'])
    assert abs(result['e_tot']-min(first['e_tot'], second['e_tot'])) < 1.e-8
    assert abs(max(t['delta'] for t in result['runs'])-abs(first['e_tot']-second['e_tot'])) < 1.e-8


def test_no_eligible_solution_at_the_budget():
    result = smartscf.multistart(small_reference('RHF'), max_macro=1)
    assert len(result['runs']) == 6 and result['selected'] is None
    assert all(t['status'] == 'macro_limit' and t['delta'] is None for t in result['runs'])


def test_stale_report_cannot_win(monkeypatch):
    mf = small_reference('RHF')
    kernel = smartscf.kernel

    def stale(*args, **kwargs):
        result = kernel(*args, **kwargs)
        result['e_tot'] -= .01
        return result

    monkeypatch.setattr(smartscf, 'kernel', stale)
    r = smartscf.multistart(mf, routes=[('lean2ah', 'ah')])
    assert r['status'] == 'rebuild_failed' and r['selected'] is None
    assert not mf.converged and r['e_tot'] is None


def test_relaxed_pcm_audit_and_summary():
    mf = small_reference('UKS', pcm=True)
    initial = mf.with_solvent.equilibrium_solvation
    result = smartscf.multistart(mf, routes=[('lean2ah', 'ah'), ('mo', 'bfgs')], conv_tol_grad=1.e-8)
    assert result['stable'] and abs(mf.e_tot-mf.energy_tot()) < 1.e-10
    mode = hard.ks_mode(mf)
    assert mode['resolved'] and mf.with_solvent.equilibrium_solvation == initial
    assert abs(mode['finite']-mode['curvature'][0]) < 1.e-6
    assert abs(result['verification']['eigenvalues'][0]-mode['curvature'][0]) < 1.e-6


def test_ranking_excludes_lower_unverified_energies():
    reference = dict(energy=-1., gradient=1.e-8, status='converged', stable=True,
                     independent=.2, finite=.2, residual=1.e-9, resolved=True, delta_energy=0.)
    bad = dict(reference, energy=-2.)
    rows = dict(failed=dict(bad, gradient=.1), unresolved=dict(bad, resolved=False),
                saddle=dict(bad, independent=-.1, finite=-.1), mismatch=dict(bad, finite=.3))
    assert hard.diagnostics(rows)['energy'] is None
    rows.update(one=reference, tie=dict(reference, energy=-1.+1.e-8), high=dict(reference, energy=-.8))
    diag = hard.diagnostics(rows)
    assert diag['energy'] == -1. and diag['lowest'] == ['one', 'tie']
    assert diag['higher']['high'] == pytest.approx(.2)
    assert diag['issues'] == dict(failed='failed', unresolved='unresolved', saddle='saddle',
                                  mismatch='unresolved')


def test_same_seed_difficult_set_replay():
    data = json.loads(hard.DATA.read_text())
    assert set(data['cases']) == set(hard.CASES) and len(data['cases']) == 8
    for name, item in data['cases'].items():
        assert tuple(item['spec']) == hard.CASES[name] and item['seed_norm'] > 0.
        rows = item['rows']
        assert tuple(rows) == hard.SOLVERS and len(rows) == 9
        assert item['diagnostics'] == hard.diagnostics(rows)
        assert all(row['macro'] <= hard.LIMIT for row in rows.values())
        if name in ('h2', 'n2', 'feo', 'cr2'):
            assert item['diagnostics']['issues']['ordinary'] == 'saddle'
            assert max(rows['ordinary']['plus'], rows['ordinary']['minus']) < 0.
            assert item['diagnostics']['issues']['lean2ah_stop'] == 'failed'
    n2, feo = (data['cases'][key]['diagnostics'] for key in ('n2', 'feo'))
    assert n2['higher']['trah'] == pytest.approx(.11906366, abs=1.e-7)
    assert feo['higher']['ao'] == pytest.approx(.07398039, abs=1.e-7)
    assert 'lean2ah' in feo['lowest']


def test_grid_orientation_replay_and_frozen_density_control():
    data = json.loads(axis.DATA.read_text())
    assert tuple(data['spec']) == hard.CASES['cof2_uks']
    rows = data['rows']
    assert len(rows) == 24
    assert max(r['ortho'] for r in rows) < 1.e-12
    assert np.ptp([r['hf_energy'] for r in rows]) < 1.e-10
    assert np.ptp([r['energy']-r['exc'] for r in rows]) < 1.e-10
    energies = {(r['level'], r['prune'], r['angle']): r['energy'] for r in rows}
    for level in (3, 5, 7):
        for prune in (True, False):
            zero = energies[level, prune, 0.]
            assert abs(energies[level, prune, 90.]-zero) < 1.e-10
            if prune:
                assert energies[level, prune, 45.]-zero < -2.9e-5
            elif level == 7:
                assert max(abs(energies[level, prune, a]-zero) for a in (11.25, 45.)) < 1.e-9
    case = json.loads(hard.DATA.read_text())['cases']['cof2_uks']
    rotation = energies[3, True, 0.]-energies[3, True, 45.]
    assert abs(energies[3, True, 0.]-case['rows']['mixed']['energy']) < 1.e-9
    assert abs(rotation/case['diagnostics']['higher']['mixed']-1.) < .001
    # Live check of the angular response. Absolute energies depend on the
    # installed B3LYP convention. Keep the pruning comparison independent.
    live = axis.scan(data['occupied'], levels=(3,), angles=(0., 45.))
    for n, prune in ((0, True), (2, False)):
        change = live[n+1]['energy']-live[n]['energy']
        assert abs(change-(energies[3, prune, 45.]-energies[3, prune, 0.])) < 1.e-8


def test_multistart_input_validation():
    mf = small_reference('RHF')
    for args in (dict(routes=None), dict(routes=[]), dict(guesses={'none': None}),
                 dict(routes=['ao']), dict(routes=[('local', 'ah')]),
                 dict(routes=[('lean2ah', 'nr')]), dict(routes=[('ao', 'AH'), ('ao', 'ah')]),
                 dict(guesses={}), dict(guesses={'bad': np.eye(2)}), dict(callback='report'),
                 dict(guesses={'bad': np.eye(2)}, dm0=np.eye(2))):
        with pytest.raises(ValueError):
            smartscf.multistart(mf, **args)
    with pytest.raises(NotImplementedError, match='UHF'):
        smartscf.multistart(small_reference('ROHF'))
