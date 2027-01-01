"""CIS-guided Davidson, independent singles and root-window checks."""
from itertools import product
from types import SimpleNamespace

import h5py
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks import adc_cis_update as controls
from benchmarks import adc_cis_update_orca as native
from benchmarks import radc_triplet
from electrolites import _adc_cis as cis
from electrolites import _adc_davidson as dav
from electrolites import _adc_symmetric, adc_charged, adc_ee


def model(n=120, s=13):
    # A hidden low state in an isolated high-diagonal singles sector.
    # A CIS truncation to the first four rows completely misses it.
    gap = np.linspace(1., 4., s)
    hf = np.diag(gap)
    hf[-2:, -2:] = [[5., -4.9], [-4.9, 5.]]
    op = np.diag(np.r_[gap, np.linspace(3., 8., n-s)])
    op[:s, :s] = hf
    rng = np.random.RandomState(31)
    op[:s-2, s:] = .01*rng.standard_normal((s-2, n-s))
    op[s:, :s-2] = op[:s-2, s:].T
    es = SimpleNamespace(_nocc=1, _nvir=s, mo_energy=np.r_[0., gap], max_memory=1.e5,
                         tol_residual=1.e-9, method_type='ee')
    eris = SimpleNamespace(oovv=(np.diag(gap)-hf)[None, None], ovvo=np.zeros((1, s, s, 1)))
    return es, eris, op


@pytest.mark.parametrize('update,each', product((False, True), repeat=2))
def test_controlled_restart(update, each):
    es, eris, op = model()
    roots = 4
    options = adc_ee.Davidson(use_cis_update=update, check_each_root=each, ninit_s=1, ndav=3)
    seen = []

    def apply(v):
        seen.append(len(v))
        return op @ v

    result = dav.solve(es, apply, op.diagonal(), roots, None, options, np, es._nvir,
                       (eris, None, False, roots))
    e, x, conv, r = result
    assert conv.all() and np.max(r) < es.tol_residual
    assert_allclose(e, np.linalg.eigvalsh(op)[:roots], atol=1.e-11, rtol=0.)
    assert_allclose(e[0], .1, atol=1.e-12, rtol=0.)
    assert_allclose(x @ x.T, np.eye(roots), atol=1.e-11, rtol=0.)
    info = es.davidson_info
    assert info['cis_guess'] == 4 and info['restarts'] > 0
    assert info['steps'] == len(info['history']) and info['matvecs'] == len(seen)
    assert info['peak_space'] <= info['max_space'] == 12
    assert info['storage_mb'] == 16.*12*len(op)/1.e6 < info['workspace_mb']
    assert info['history'][-1][1] < es.tol_residual
    assert info['history'][-2][1] >= es.tol_residual
    assert info['max_residual'] == max(r)
    assert_allclose(info['joint_residual'], np.linalg.norm(r), atol=1.e-14, rtol=0.)


def test_restricted_matrix_and_disk(tmp_path):
    rng = np.random.RandomState(7)
    no, nv = 4, 6
    n = no*nv
    e = np.arange(no+nv, dtype=float)
    es = SimpleNamespace(_nocc=no, _nvir=nv, mo_energy=e)
    exchange, direct = rng.standard_normal((2, n, n))
    exchange += exchange.T
    direct += direct.T
    gaps = (e[no:]-e[:no, None]).ravel()
    matrix = np.diag(gaps)+2*direct-exchange
    rows = np.r_[4:10, 16:21]
    with h5py.File(tmp_path/'eri.h5', 'w') as f:
        eris = SimpleNamespace(
            oovv=f.create_dataset('oovv', data=exchange.reshape(no, nv, no, nv).transpose(0, 2, 1, 3)),
            ovvo=f.create_dataset('ovvo', data=direct.reshape(no, nv, no, nv).transpose(0, 1, 3, 2)))
        for k in (1, 5, len(rows), n):
            g, d, take, a = cis.matrix(es, eris, size=k, rows=rows)
            assert_array_equal(g, gaps[rows])
            assert_allclose(d, matrix.diagonal()[rows], atol=1.e-12, rtol=0.)
            assert_array_equal(take, np.sort(np.argsort(d)[:k]))
            assert_allclose(a, matrix[np.ix_(rows[take], rows[take])], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('kwargs', [dict(ninit_s=-1), dict(ninit_s=1.5), dict(ninit_s=True),
                                    dict(ndav=1), dict(ndav=None), dict(max_cycle=0),
                                    dict(max_memory=-1), dict(max_memory=np.nan),
                                    dict(check_each_root=1), dict(use_cis_update='false')])
def test_invalid_controls(kwargs):
    with pytest.raises((ValueError, TypeError)):
        adc_ee.Davidson(**kwargs)


def test_budget_and_failure(monkeypatch):
    es, eris, op = model()

    def run(**kwargs):
        options = adc_ee.Davidson(**kwargs)
        return dav.solve(es, lambda v: op @ v, op.diagonal(), 4, None, options, np,
                         es._nvir, (eris, None, False, 4))

    with pytest.raises(RuntimeError, match='Davidson failed'):
        run(max_cycle=1)
    run(max_memory=.16)
    small = es.davidson_info
    assert small['max_space'] < len(op) and small['workspace_mb'] <= .16

    def forbidden(*args, **kwargs):
        raise AssertionError('budget must be checked before the CIS allocation')

    monkeypatch.setattr(cis, 'matrix', forbidden)
    with pytest.raises(MemoryError, match='Davidson'):
        run(max_memory=.001)


def test_recheck_original_operator():
    es, eris, op = model(13)
    # All roots are present in one step. Mutate only the final action.
    counter = 0

    def sigma(x):
        nonlocal counter
        counter += 1
        return op @ x+(x if counter > len(op) else 0.)

    with pytest.raises(ArithmeticError, match='physical ADC'):
        dav.solve(es, sigma, op.diagonal(), len(op), None, adc_ee.Davidson(), np, es._nvir,
                  (eris, None, False, len(op)))


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'singlet_core', 'triplet_core', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_ao_response_and_determinants(monkeypatch, mode, fit):
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected legacy eigensolver call')

    monkeypatch.setattr(_adc_symmetric, '_seeds', forbidden)
    monkeypatch.setattr(_adc_symmetric, 'dense_block', forbidden)
    controls.tiny(mode, fit)


@pytest.mark.parametrize('mode', ['singlet_core', 'triplet_core'])
@pytest.mark.parametrize('corr,both', [(False, True), (True, False), (True, True)])
def test_nonprefix_cvs(mode, corr, both):
    controls.tiny(mode, True, corr=corr, both=both)


def test_multiplet_and_controls():
    mf = radc_triplet.reference('lih')
    result = adc_ee.solve(mf, 2, solver='davidson')
    assert result.window_sizes == (2, 3) and len(result.E) == 3
    assert [q['roots'] for q in result.davidson_history] == [4, 5]
    assert [q['requested'] for q in result.davidson_history] == [2, 3]
    assert_array_equal(result.rank_check['observed'][-1], [1, 3])
    assert_allclose(result.E[1], result.E[2], atol=1.e-12, rtol=0.)
    for solver in ('davidson', adc_ee.Davidson()):
        with pytest.raises(ValueError, match='solver'):
            adc_charged.solve(mf, 'ip', solver=solver)


@pytest.mark.parametrize('each,update', product((True, False), repeat=2))
def test_first_correction(monkeypatch, each, update):
    # The first root is already exact, the second is coupled to a double.
    # Keep the ADC, CIS and Fock diagonals deliberately different.
    es, eris, _ = model(6, 4)
    op = np.diag([1., 2., 4., 5., 6., 7.])
    op[1, 2] = op[2, 1] = .2
    op[1, 5] = op[5, 1] = .3
    trial = np.eye(6)[:2]
    options = adc_ee.Davidson(check_each_root=each, use_cis_update=update)
    monkeypatch.setattr(dav, '_start', lambda *args: (trial, 2))

    def correction(values, *args, **kwargs):
        # Singles 2 has CIS and Fock entries 5 and 3. Double 5 is fixed.
        expected = np.zeros((1 if each else 2, 6))
        expected[-1, 2] = .2/(2.-(5. if update else 3.))
        expected[-1, 5] = .3/(2.-7.)
        assert_allclose(values, expected, atol=1.e-14, rtol=0.)
        raise StopIteration

    monkeypatch.setattr(dav, '_next', correction)
    with pytest.raises(StopIteration):
        dav.solve(es, lambda v: op @ v, op.diagonal(), 2, None, options, np,
                  es._nvir, (eris, None, False, 2))


@pytest.mark.parametrize('ndav,ninit,expected', [(3, 0, 60), (21, 0, 63), (3, 6, 18),
                                                    (3, 1, 3), (40, 0, 91)])
def test_cis_multiplier_uses_request_not_guards(monkeypatch, ndav, ninit, expected):
    es, eris, op = model(105, 91)
    options = adc_ee.Davidson(ndav=ndav, ninit_s=ninit)

    def capture(*args, size, **kwargs):
        assert size == expected
        raise StopIteration

    monkeypatch.setattr(cis, 'matrix', capture)
    with pytest.raises(StopIteration):
        dav.solve(es, None, op.diagonal(), 5, None, options, np, es._nvir, (eris, None, False, 3))


def test_native_controls_and_misleading_success():
    records = native.archive()
    assert native.audit(records) == dict(count=44, accepted=38, collapsed=1, limit=2,
                                         diagonal=1, svd=2, zero_exit_abort=5)
    for system in native.blocks.SYSTEMS:
        for label, solver in (('off', 'Fock'), ('preset', 'CIS')):
            value = records[system+'/'+label]
            assert value['update'] == solver and value['normal'] and value['converged']
    assert records['water/joint']['batches'][0]['status'] == 'diagonal'
    for key in ('methanal/joint', 'methanal/both'):
        batch, = records[key]['batches']
        assert batch['status'] == 'svd' and sum(batch['complex_echoes']) > 0
    bad = records['water/both']
    assert bad['normal'] and bad['converged'] and not bad['exit']
    assert not set(native.RESULTS).intersection(bad)
    assert max(abs(x) for x in bad['collapsed']['ev']) < 1.e-6
    assert min(records['water/preset']['ev']) > 8.


@pytest.mark.parametrize('key,field,value', [
    ('methanal/dav21', 'cis_guess', 60), ('water/off', 'update', 'CIS'),
    ('water/joint', 'check', 'for each root separately'),
    ('lih/preset', 'residuals', [float('nan')]), ('water/both', 'ev', [1., 2., 3.]),
    ('water/limit_joint', 'normal', True), ('methanal/dav30', 'ndav', 3),
])
def test_reject_bad_archive(key, field, value):
    records = native.archive()
    records[key][field] = value
    with pytest.raises(ValueError):
        native.audit(records)


def test_omit_an_interior_root_and_retry(monkeypatch):
    mf = radc_triplet.reference()
    baseline = adc_ee.solve(mf, 4)
    solve = dav.solve

    def wrong_window(es, sigma, diag, count, *args):
        if count != 5:
            return solve(es, sigma, diag, count, *args)
        values = solve(es, sigma, diag, count+1, *args)
        return tuple(x[[0, 2, 3, 4, 5]] for x in values)

    monkeypatch.setattr(dav, 'solve', wrong_window)
    raw = adc_ee.solve(mf, 3, solver='davidson', verify_count=False)
    assert max(raw.residual) < 1.e-9
    assert_allclose(raw.E, baseline.E[[0, 2, 3]], atol=1.e-10, rtol=0.)
    with pytest.raises(RuntimeError, match='spectral ranks'):
        adc_ee.solve(mf, 3, max_roots=3, solver='davidson')
    result = adc_ee.solve(mf, 3, solver='davidson')
    assert result.window_sizes == (3, 4) and len(result.davidson_history) == 2
    assert_allclose(result.E, baseline.E[:3], atol=1.e-10, rtol=0.)
    assert_allclose(result.P, baseline.P[:3], atol=1.e-9, rtol=0.)


def test_partial_and_complete_rank_losses():
    rng = np.random.RandomState(98)
    basis = np.eye(8)[:2]
    values = np.eye(8)[[2, 2]]
    for trial, expected in ((values, 1), (basis, 2)):
        block, lost = dav._next(trial, basis, 2, rng, np, replenish=False)
        assert len(block) == expected and lost == (1 if trial is values else 2)
        assert_allclose(block @ block.T, np.eye(expected), atol=1.e-13)
        assert_allclose(block @ basis.T, 0., atol=1.e-13)
