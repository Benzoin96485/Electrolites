"""Physical SCF handover, local rejection, fresh histories and shared budget."""
import json

import numpy as np
import pytest

from benchmarks import smartscf_lean as archive
from benchmarks.smartscf import small_reference as reference, tight
from electrolites import smartscf


def counts(r):
    advances = 0
    for t in r['history']:
        assert t['macro'] == advances
        advances += t['accepted']
    assert advances == r['macro']
    assert len(r['history']) == advances+r['rejected']


@pytest.mark.parametrize('start,method', [('lean', 'bfgs'), ('lean2ah', 'ah')])
@pytest.mark.parametrize('kind', ['RHF', 'UHF', 'RKS', 'UKS'])
def test_fresh_handover(kind, start, method):
    mf = reference(kind)
    cycles, trials = [], []
    mf.callback = lambda env: cycles.append(env['cycle'])
    old = (mf.callback, mf.max_cycle, mf.conv_tol, mf.conv_tol_grad, mf.chkfile, mf.diis)
    r = smartscf.kernel(mf, start=start, method=method, callback=trials.append, conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['fallback'] is None
    assert trials == r['history']
    counts(r)
    assert old == (mf.callback, mf.max_cycle, mf.conv_tol, mf.conv_tol_grad, mf.chkfile, mf.diis)
    event = r['events'][0]
    n = event['macro']
    assert event['reason'] == 'handover' and n and cycles == list(range(n))
    assert event['threshold'] == (.0333 if start == 'lean' else .0001)
    opening = r['history'][:n]
    assert all(t['kind'] == 'lean' for t in opening)
    assert all(min(t['error'], t['peak']) > event['threshold'] for t in opening[:-1])
    assert min(event['error'], event['peak']) <= event['threshold']
    kinds = [t['kind'] for t in r['history'][n:] if t['accepted']]
    if start == 'lean2ah':
        assert kinds and set(kinds) == {'ah'}
    else:
        assert kinds[0] == 'fdii' and 'bfgs' in kinds
    control = tight(reference(kind))
    assert abs(control.e_tot-r['e_tot']) < 2.e-9
    np.testing.assert_allclose(mf.make_rdm1(), control.make_rdm1(), atol=3.e-7, rtol=0.)


@pytest.mark.parametrize('indicator', ['diis', 'gradient'])
def test_either_handover_measure_can_trigger(indicator, monkeypatch):
    from electrolites import _smartscf_lean

    values = (1.e-4, .2) if indicator == 'diis' else (.2, 1.e-4)
    monkeypatch.setattr(_smartscf_lean, '_measures', lambda env: values)
    mf = reference('RHF')
    dm = mf.get_init_guess()
    r = smartscf.kernel(mf, dm0=dm, start='lean', method='diis', max_macro=2)
    assert r['events'][0]['trigger'] == indicator
    assert r['status'] == 'macro_limit'
    assert [t['kind'] for t in r['history']] == ['lean', 'fdii']
    counts(r)


def fail_ah(*args):
    return None, dict(reason='micro_limit', products=0, residual=.1)


def test_rejected_ah_resumes_only_from_saved_orbitals(monkeypatch):
    monkeypatch.setattr(smartscf, '_krylov', fail_ah)
    args = dict(start='lean2ah', method='ah', conv_tol_grad=1.e-8)
    seed = reference('RHF')
    stopped = smartscf.kernel(seed, fallback=False, **args)
    assert stopped['status'] == 'local_rejected' and not seed.converged
    assert abs(stopped['e_tot']-stopped['history'][-1]['energy']) < 1.e-10
    assert all(t['kind'] == 'lean' for t in stopped['history'])
    mf = reference('RHF')
    dm, solvers, trials = [], [], []
    persistent = mf.diis = mf.DIIS(mf)
    mf.callback = lambda e: (dm.append(e['dm_last']), solvers.append(e['mf_diis']))
    r = smartscf.kernel(mf, callback=trials.append, **args)
    assert r['converged'] and r['stable'] and r['fallback'] == 'lean'
    assert r['events'][-1]['reason'] == 'local_rejected'
    n = stopped['macro']
    np.testing.assert_allclose(dm[n], seed.make_rdm1(), atol=2.e-11, rtol=0.)
    assert solvers[0] is not solvers[n] and all(s is not persistent for s in solvers)
    assert mf.diis is persistent and persistent.get_num_vec() == 0
    assert {t['kind'] for t in trials[n:]} == {'lean_resume'}
    assert trials == r['history']
    counts(r)
    short = smartscf.kernel(reference('RHF'), max_macro=n+1, **args)
    assert short['status'] == 'macro_limit' and short['macro'] == n+1
    assert short['history'][-1]['kind'] == 'lean_resume'
    counts(short)


def test_far_rejection_uses_trah(monkeypatch):
    monkeypatch.setattr(smartscf, '_krylov', fail_ah)
    r = smartscf.kernel(reference('RHF'), start='lean2ah', method='ah',
                        handover_threshold=1., conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['fallback'] == 'trah'
    assert r['events'][-1]['reason'] == 'local_rejected'
    assert r['history'][1]['kind'].startswith('trah_')
    counts(r)


def test_stalled_ordinary_stage_uses_lowest_energy_instead_of_ah(monkeypatch):
    mf = reference('RHF')
    original = mf.kernel

    def stagnate(dm0=None):
        observe = mf.callback

        first = {}

        def repeat(env):
            if env['cycle'] == 0:
                first.update(env)
                observe(env)
            else:
                # Repeat the first, higher-energy physical determinant.
                # The first TRAH build must restore the second state.
                observe(env)
                for i in range(2, 20):
                    observe(dict(first, cycle=i))

        mf.callback = repeat
        original(dm0=dm0)

    monkeypatch.setattr(mf, 'kernel', stagnate)
    r = smartscf.kernel(mf, start='lean2ah', method='ah', conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['fallback'] == 'trah'
    assert r['events'][0]['reason'] == 'stagnation' and r['events'][0]['macro'] == 20
    assert r['history'][1]['energy'] < r['history'][19]['energy']-1.e-4
    assert abs(r['events'][0]['restart_energy']-r['history'][1]['energy']) < 1.e-9
    assert r['history'][20]['kind'].startswith('trah_')
    counts(r)


def test_no_threshold_crossing():
    args = dict(start='lean2ah', method='ah', handover_threshold=1.e-15)
    r = smartscf.kernel(reference('RHF'), **args)
    assert r['converged'] and r['stable'] and not r['events']
    assert all(t['kind'] == 'lean' for t in r['history'])
    one = smartscf.kernel(reference('RHF'), max_macro=1, **args)
    assert one['status'] == 'macro_limit' and not one['converged']
    assert one['macro'] == 1 and not one['events']


def test_ordinary_driver_can_stop_before_the_handover():
    mf = reference('RHF')
    mf.check_convergence = lambda env: True
    r = smartscf.kernel(mf, start='lean', handover_threshold=1.e-15)
    assert r['macro'] == 1 and r['status'] == 'lean_stopped'
    assert not r['converged'] and not mf.converged


def test_callback_failure_restores_settings():
    mf = reference('RHF')
    mf.max_cycle = 10
    old = mf.chkfile

    def interrupt(row):
        raise RuntimeError('user interruption')

    with pytest.raises(RuntimeError, match='interruption'):
        smartscf.kernel(mf, start='lean', callback=interrupt)
    assert mf.callback is None and mf.max_cycle == 10 and mf.chkfile == old


def test_lean_options():
    mf = reference('RHF')
    for options in (dict(start='lean', frozen=[0]), dict(start='lean2ah', method='bfgs'),
                    dict(start='lean', window=(1, 5)), dict(handover_threshold=1.),
                    dict(start='lean', handover_threshold=0.), dict(start='lean', mo_min=10)):
        with pytest.raises(ValueError):
            smartscf.kernel(mf, **options)
    with pytest.raises(NotImplementedError, match='UHF'):
        smartscf.kernel(reference('ROHF'), start='lean')


def test_native_handover_termination_and_controls():
    rows = json.loads(archive.DATA.read_text())['rows']
    assert len(rows) == 31 and set(rows) == set(dict(archive.inputs()))
    assert rows['rhf-lean2ah'] == rows['rhf-repeat']
    assert rows['rhf-lean2ah-early']['status'] == 'TRAH'
    assert rows['rhf-lean2ah-late']['handover'] is None
    assert rows['rhf-simple-lean2ah']['handover'] is None
    for name in ('rhf', 'uhf', 'rks', 'uks', 'h2', 'n2', 'feo'):
        row = rows[name+'-lean2ah']
        assert 'energy' not in row and row['status'] == 'LAPACK'
        assert row['routine'] == 'dgetrf' and row['info'] == -4
        assert row['failed_ah'] == row['smart_steps'] == 4
        assert row['smart_status'] == 'SECOND_ORDER_REJECTED_CLOSE'
        assert row['resume'] == 'SOSCF' and row['threshold'] == 1.e-4
        assert abs(row['restart_energy']-row['last_smart_energy']) < 1.e-9
        control = rows[name+'-pure-diis']
        assert control['status'] == 'DIIS' and control['failed_ah'] == 4
        mixed = rows[name+'-leanscfstart']
        assert mixed['threshold'] == .0333 and mixed['handover'] >= 1
        if name == 'feo':
            assert mixed['status'] == 'MAXITER' and 'energy' not in mixed
        else:
            assert abs(mixed['energy']-control['energy']) < 2.e-10


@pytest.mark.parametrize('key', archive.REFERENCE)
def test_nososcf_saddles(key):
    row = json.loads(archive.DATA.read_text())['rows'][key]
    audit = archive.native(key.split('-')[0], row)
    assert abs(audit['delta_orca']) < 3.e-9 and audit['gradient'] < 2.e-7
    assert abs(audit['curvature'][0]-audit['finite']) < 3.e-6
    assert max(audit['delta_plus'], audit['delta_minus']) < -1.e-7
    assert audit['status'] == 'converged' and audit['saddles'] >= 1
    assert audit['followed_energy'] < audit['energy']-1.e-4
    if key.startswith('feo'):
        assert audit['pairs'] == 944
        np.testing.assert_allclose(audit['curvature'][:2], -.002549307, atol=2.e-8)
