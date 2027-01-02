"""Common-reference orbital DIIS, switches, and native failure controls."""
import json

import numpy as np
import pytest

from benchmarks import smartscf_kdiis as archive
from benchmarks.smartscf import small_reference as reference, tight
from electrolites import _smartscf_kdiis as kdiis
from electrolites import smartscf, trah


@pytest.mark.parametrize('kind', ['RHF', 'UHF'])
def test_reference_coordinates_are_independent_of_occupied_gauge(kind):
    mf = reference(kind)
    c, occ = trah._guess(mf, None)
    order = np.random.default_rng(14).permutation(c.shape[-1])
    model = trah._Model(mf, c[..., order], occ[..., order], frozen=[0])
    point = trah._Point(model, model.start)
    origin = kdiis._frame(point)
    rng = np.random.default_rng(11)
    parts, target = [], []
    for s, c0 in enumerate(origin):
        i = np.flatnonzero(model.free[s] & (model.occ_host[s] > 0))
        a = np.flatnonzero(model.free[s] & (model.occ_host[s] == 0))
        raw = .15*rng.normal(size=(len(a), len(i)))
        x = np.zeros((model.nmo, model.nmo))
        x[np.ix_(a, i)] = raw
        x = x-x.T
        eye = np.eye(model.nmo)
        u = np.linalg.solve(eye-x/2, eye+x/2)
        gauge = eye.copy()
        for idx in (a, i):
            gauge[np.ix_(idx, idx)] = np.linalg.qr(rng.normal(size=(len(idx),)*2))[0]
        target.append(c0 @ u @ gauge)
        parts.append(raw.ravel())
    theta = kdiis._coordinates(model, origin, target)
    np.testing.assert_allclose(theta, np.concatenate(parts), atol=2.e-13, rtol=0.)
    aligned = model.rotate(origin, theta)
    update, shift = kdiis._update(point, origin, .1)
    assert shift >= 0.
    for s, (c1, c2) in enumerate(zip(aligned, target)):
        n = model.occ[s]
        np.testing.assert_allclose((c1*n) @ c1.T, (c2*n) @ c2.T, atol=2.e-12, rtol=0.)
    # Kollmar Eq. 84 in a common semicanonical spin frame. Rebuild F
    # from the original determinant to make the check gauge independent.
    f = np.asarray(mf.get_fock(dm=mf.make_rdm1(c, occ))).reshape(model.nset, len(order), -1)
    expected = []
    for s, (a, i) in enumerate(model.pairs):
        block = origin[s].T @ f[s] @ origin[s]
        e = np.diag(block)
        gaps = e[a]-e[i]
        coupling = block[a, i]
        delta = max(0., max(np.maximum(1.e-6, abs(coupling)/.1)-gaps))
        expected.append(-coupling/(gaps+delta))
    np.testing.assert_allclose(update, np.concatenate(expected), atol=1.e-12, rtol=0.)


def test_theta_plus_update_is_translation_covariant():
    rng = np.random.default_rng(18)
    theta = rng.normal(size=(4, 10))
    q = rng.normal(size=(4, 10))
    target = kdiis._predict(list(zip(theta, q)), np)
    z = np.linalg.solve(q @ q.T, np.ones(4))
    np.testing.assert_allclose(target, (z/z.sum()) @ (theta+q), atol=1.e-12, rtol=0.)
    move = 20*rng.normal(size=10)
    shifted = kdiis._predict(list(zip(theta+move, q)), np)
    np.testing.assert_allclose(shifted-target, move, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('start', ['mo', 'mixed'])
@pytest.mark.parametrize('kind,method', [('RHF', 'diis'), ('UHF', 'bfgs'), ('RKS', 'ah'),
                                         ('UKS', 'nr'), ('RHF', 'auto')])
def test_mo_openings_and_handover(start, kind, method):
    mf = reference(kind)
    r = smartscf.kernel(mf, start=start, method=method, mo_collect=.2, mo_start=.05,
                        mo_min=2, mo_memory=4, conv_tol_grad=1.e-8)
    assert r['stable'] and r['converged'] and r['fallback'] is None
    assert abs(mf.e_tot-tight(reference(kind)).e_tot) < 2.e-9
    accepted = [x for x in r['history'] if x['accepted']]
    assert accepted[0]['kind'] == 'fdii'
    rotations = [t for t in accepted if t['kind'] == 'modiis']
    assert rotations and max(t['vectors'] for t in rotations) <= 4
    assert max(t['displacement'] for t in rotations) <= .1+1.e-12
    kinds = [x['kind'] for x in accepted]
    if start == 'mo':
        assert 'aodiis' not in kinds and kinds[1] == 'modiis'
        assert rotations[0]['vectors'] == 1
    else:
        assert kinds[1] == 'aodiis' and rotations[0]['macro'] >= 2
        assert rotations[0]['vectors'] >= 2
    if method != 'diis':
        assert ('bfgs' if method == 'auto' else method) in kinds


@pytest.mark.parametrize('trigger', ['error', 'gradient'])
def test_either_trigger_collects_and_launches(trigger):
    mf = reference('RHF')
    model = trah._Model(mf, *trah._guess(mf, None))
    run = smartscf._Run(model, None)
    run.macro = 3
    threshold = 1.e-6 if trigger == 'error' else 1.
    error = 1.e-7 if trigger == 'error' else 10.
    solver = kdiis.KDIIS(False, .1, threshold, threshold, 3, 1, 3)
    assert solver.step(run, error) is not None
    assert run.events[-1]['reason'] == 'launch'
    peak = run.events[-1]['peak']
    assert min(peak, error) <= threshold < max(peak, error)


def test_explicit_one_point_ignores_mixed_thresholds_and_limits_increment(monkeypatch):
    trial = []
    original = kdiis._predict

    def spy(history, xp):
        target = original(history, xp)
        trial.append((float(np.max(abs(target))), float(np.max(abs(target-history[-1][0])))))
        return target

    monkeypatch.setattr(kdiis, '_predict', spy)
    r = smartscf.kernel(reference('RHF'), start='mo', method='diis', max_macro=6,
                        mo_start_iter=1000, mo_collect=1.e-20, mo_start=1.e-20,
                        mo_memory=1, mo_min=6, max_first_order=.01, fallback=False)
    assert r['macro'] == 6 and [t['kind'] for t in r['history']] == ['fdii']+['modiis']*5
    assert max(x for x, _ in trial) > .02
    assert max(dx for _, dx in trial) <= .01+1.e-12


def test_mixed_retires_mo_and_continues_with_ao(monkeypatch):
    monkeypatch.setattr(kdiis, '_predict', lambda *args: None)
    r = smartscf.kernel(reference('RHF'), start='mixed', method='diis', mo_start_iter=2,
                        mo_min=2, mo_collect=1., mo_start=1., conv_tol_grad=1.e-8)
    assert r['converged'] and r['fallback'] is None
    events = [e['reason'] for e in r['events'] if e['kind'] == 'modiis']
    assert events.count('reset') == events.count('retire') == 1
    assert events.count('drop') == 2
    assert all(t['kind'] in ('aodiis', 'fdii') for t in r['history'])
    failed = smartscf.kernel(reference('RHF'), start='mo', method='diis',
                             camp_king=False, fallback=False)
    assert failed['status'] == 'no_descent'
    assert [t['kind'] for t in failed['history']] == ['fdii']


def test_bfgs_rejection_after_explicit_opening_has_no_ao_history(monkeypatch):
    monkeypatch.setattr(smartscf._Secants, 'apply', lambda self, g, inverse: -g)
    r = smartscf.kernel(reference('RHF'), start='mo', method='bfgs', conv_tol_grad=1.e-8)
    assert r['converged'] and r['fallback'] is None
    retire = next(e for e in r['events'] if e['reason'] == 'retire')
    assert retire['saved_diis'] == 0
    assert all(t['kind'] in ('modiis', 'fdii') for t in r['history'])


def test_native_controls_do_not_treat_maxiter_as_converged():
    rows = json.loads(archive.DATA.read_text())['rows']
    assert set(rows) == set(dict(archive.inputs())) and len(rows) == 39
    assert rows['rhf-modiis-bfgs'] == rows['repeat'] == rows['alias']
    assert rows['tight-limit']['unchanged_tail'] == 146
    assert rows['mixed']['status'] == 'SmartSCF'
    assert rows['threshold']['bfgs_launch'] == [3, 1.e-12]
    for system in archive.SYSTEMS:
        key = system+'-modiis-bfgs'
        failure = rows[key]
        assert failure['status'] == 'MAXITER' and 'energy' not in failure
        assert failure['bfgs_launch'] == [3, 1.e-4]
        assert failure['mo'] and not failure['ao'] and failure['bdiis']
        assert failure['max_tail_de'] < 3.e-13 and failure['restored']
        assert failure['opening_energies'][-1] == failure['last_smart_energy']
        assert failure['opening_gradients'][-1] == failure['last_smart_gradient']
        assert failure['opening'] == ['BFGS', 'BDIS', 'BFGS', 'C-K']
        assert failure['unchanged_tail'] == failure['no_more_repair'] == 96
        comparator = rows['no-bdiis' if system == 'rhf' else key+'-no-bdiis']
        assert comparator['status'] == 'SmartSCF'
        assert abs(comparator['energy']-rows[system+'-modiis']['energy']) < 1.e-9


@pytest.mark.parametrize('key', archive.SADDLES)
def test_distinct_stationary_n2_determinants_are_both_saddles(key):
    row = json.loads(archive.DATA.read_text())['rows'][key]
    audit = archive.native('n2', row)
    assert abs(audit['delta_orca']) < 2.e-9
    assert audit['gradient'] < 1.e-7 and abs(audit['s2']) < 1.e-10
    assert audit['curvature'][0] < -.5
    assert abs(audit['curvature'][0]-audit['finite']) < 5.e-7
    assert max(audit['delta_plus'], audit['delta_minus']) < -2.e-5
    assert audit['status'] == 'converged' and audit['saddles'] >= 1
    assert audit['followed_energy'] < audit['energy']-.1


def test_options():
    for kwargs in (dict(mo_min=7), dict(mo_memory=0), dict(mo_min=False),
                   dict(mo_collect=-1.), dict(mo_start_iter=0), dict(mo_start=np.nan)):
        with pytest.raises(ValueError):
            smartscf.kernel(reference('RHF'), start='mixed', **kwargs)
    with pytest.raises(NotImplementedError, match='UHF'):
        smartscf.kernel(reference('ROHF'), start='mo')
