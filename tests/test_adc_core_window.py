"""CPU mixed CVS windows, independent physical counts and failure injection."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks import adc_core_window as bench, radc_cvs
from electrolites import _adc_core_valence as cv, _adc_symmetric, adc_ee, adc_ops, adc_rixs
from electrolites import radc_count, uadc_count


@pytest.fixture(scope='module')
def water():
    return adc_ee.solve(radc_cvs.reference(), 2, frozen=(0,))


@pytest.mark.parametrize('name', ['water', 'selected', 'radical', 'unequal'])
@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('both', [False, True])
def test_determinants_and_counts(name, fit, both):
    result = bench.determinants(name, fit=fit, both=both)
    assert result['cuts'] > 5 and result['gram'] < 1.e-10


def test_native_controls():
    rows = list(bench.native())
    assert [row['roots'] for row in rows] == [3, 4, 5, 3]
    # Upstream fixes or BLAS differences can change the native outcomes.
    for row in rows[:3]:
        assert row['dimension'] == 75
        assert len(row['native']['norms']) == row['roots']+1
        assert row['error'] < 1.e-9
        assert_allclose(row['checked'][:3], [20.0234103247, 20.3348971569, 20.3612036191],
                        atol=1.e-8, rtol=0.)
    row = rows[-1]
    assert row['dimension'] == 440 and row['native']['last_axis'] == (6, 4, 3, 3)
    assert_allclose(row['checked'], [19.7389377629, 19.7394417150, 19.8930320399],
                    atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('omit', [0, 2], ids=['first', 'guard'])
def test_count_recovers_an_omitted_state(charge, omit, monkeypatch):
    mf, holes, _ = bench._cases('radical' if charge else 'water')
    val = adc_ee.solve(mf, 2, frozen=1)
    reference = adc_ee.solve(mf, 3, ncvs=1)
    original = _adc_symmetric.solve_block
    counter = uadc_count if charge else radc_count
    sizes, transforms = [], []
    transform = cv._integrals

    def solve(es, sigma, diag, size, *args, **kw):
        sizes.append(size)
        if len(sizes) > 1:
            return original(es, sigma, diag, size, *args, **kw)
        # Perfectly orthonormal, converged eigenvectors with a missing level.
        result = original(es, sigma, diag, size+1, *args, **kw)
        return tuple(np.delete(x, omit, axis=0) for x in result)

    def integrals(*args):
        transforms.append(args[0])
        return transform(*args)

    monkeypatch.setattr(_adc_symmetric, 'solve_block', solve)
    monkeypatch.setattr(cv, '_integrals', integrals)
    v, w = val.U.copy(), val.E.copy()
    b = adc_ops.core_states(val, holes, 2)
    assert b.window_sizes == tuple(sizes) == (4, 6)
    assert len(transforms) == 1
    assert_array_equal(v, val.U)
    assert_array_equal(w, val.E)
    assert b.guard_rank_check['complete']
    assert_allclose(np.r_[b.E, b.next_energy], reference.E[:3], atol=1.e-10, rtol=0.)
    assert b.gram_error < 1.e-10
    assert len(b.E) == b.U.shape[1] == len(b.residual) == 2
    for x in (b.E, b.U, b.residual, b.guard_energies, b.guard_residuals):
        assert not x.flags.writeable
    # A fresh public audit uses a new integral transform.
    assert counter.audit(b)['complete']
    assert len(transforms) == 2


def test_persistent_omission_fails_closed(water, monkeypatch):
    original = _adc_symmetric.solve_block
    sizes = []

    def omit(es, sigma, diag, size, *args, **kw):
        sizes.append(size)
        return tuple(x[1:] for x in original(es, sigma, diag, size+1, *args, **kw))

    monkeypatch.setattr(_adc_symmetric, 'solve_block', omit)
    with pytest.raises(RuntimeError, match='ranks disagree after 10 roots'):
        adc_ops.core_states(water, (0,), 1)
    assert sizes[0] == 3 and sizes[-1] == 10


def test_outer_cut_finds_neighbour_beyond_the_upper_enclosure(water, monkeypatch):
    from types import SimpleNamespace
    from pyscf.adc import radc

    parent = radc.RADC(water._scf)
    parent._adc_es = SimpleNamespace(tol_residual=1.e-9)
    w = np.array([1., 2., 2.+7.e-9, 3., 4., 5.])
    cuts = []

    def solve(es, sigma, diag, size, *args, **kw):
        ix = [0, 1, 3] if not cuts else np.arange(size)
        return w[ix], np.eye(len(w))[ix], np.ones(size, bool), np.zeros(size)

    def count(adc, thresholds, **kw):
        cuts.append(thresholds)
        return dict(count=np.searchsorted(w, thresholds))

    monkeypatch.setattr(_adc_symmetric, 'solve_block', solve)
    monkeypatch.setattr(radc_count, 'below', count)
    result = cv._audited_window(parent, lambda x: w*x, w, (len(w),), len(w), 1)
    # All the inner brackets on the first attempt were correct. The
    # extra cut alone sees the near neighbour of the omitted pole.
    assert cuts[0][-2] < w[2] < cuts[0][-1]
    assert result[-1] == (3, 4)
    assert_array_equal(result[-2]['observed'], [[0, 1], [1, 3]])


@pytest.mark.parametrize('fault', ['zero', 'duplicate', 'shifted', 'unconverged', 'nan', 'reversed'])
def test_bad_eigenpair_cannot_reach_counter(water, monkeypatch, fault):
    original = _adc_symmetric.solve_block

    def broken(*args, **kw):
        w, v, conv, estimate = original(*args, **kw)
        if fault == 'zero':
            w[:] = v[:] = 0.
        elif fault == 'duplicate':
            v[0], w[0] = v[1], w[1]
        elif fault == 'shifted':
            w += 1.e-6
        elif fault == 'unconverged':
            conv[-1] = False
        elif fault == 'reversed':
            return w[::-1], v[::-1], conv[::-1], estimate[::-1]
        return w, v, conv, np.full_like(estimate, np.nan if fault == 'nan' else 0.)

    def forbidden(*args, **kw):
        raise AssertionError('bad eigenvectors must be rejected before the count')

    monkeypatch.setattr(_adc_symmetric, 'solve_block', broken)
    monkeypatch.setattr(radc_count, 'below', forbidden)
    with pytest.raises(RuntimeError, match='CPU CVS-EE'):
        adc_ops.core_states(water, (0,), 2)


@pytest.mark.parametrize('problem', ['first', 'persistent', 'unrelated'])
def test_clearance_retry(water, monkeypatch, problem):
    original = radc_count.below
    cuts = []

    def count(adc, thresholds, **kw):
        cuts.append(thresholds)
        if problem == 'unrelated':
            raise ValueError('invalid core selection')
        if len(cuts) == 1 or problem == 'persistent':
            raise ValueError('move the threshold away from a doubles pole')
        return original(adc, thresholds, **kw)

    monkeypatch.setattr(radc_count, 'below', count)
    if problem == 'first':
        core = adc_ops.core_states(water, (0,), 2)
        assert len(cuts) == 2 and cuts[1][0] < cuts[0][0]
        assert core.guard_rank_check['margin'] == 7.5e-9
    else:
        match = 'move the threshold' if problem == 'persistent' else 'invalid core selection'
        with pytest.raises(ValueError, match=match):
            adc_ops.core_states(water, (0,), 2)
        assert len(cuts) == (3 if problem == 'persistent' else 1)


def test_pi_group_on_either_side():
    mf = radc_cvs.reference('Li 0 0 0; H 0 0 1.6')
    a = adc_ee.solve(mf, 4, frozen=1)
    one, two, three = [adc_ops.core_states(a, (0,), k) for k in (1, 2, 3)]
    assert_allclose(one.guard_energies, three.E[1:3], atol=1.e-10, rtol=0.)
    assert_allclose(two.next_energy, two.E[-1], atol=1.e-10, rtol=0.)
    assert not one.truncated_multiplet and two.truncated_multiplet and not three.truncated_multiplet
    assert two.guard_rank_check['complete'] and not radc_count.audit(two)['complete']
    with pytest.raises(ValueError, match='incomplete degenerate'):
        adc_ops.core_valence(a, two, group_degenerate=True)
    with pytest.raises(ValueError, match='incomplete degenerate'):
        adc_rixs.analyze(a, two)
    assert adc_rixs.analyze(a, two, core_indices=[0])['core_groups'] == ((0,),)
    assert adc_rixs.analyze(a, three)['core_groups'] == ((0,), (1, 2))


def test_neon_high_multiplicity_guard():
    mf = radc_cvs.reference('Ne 0 0 0', '6-31g')
    a = adc_ee.solve(mf, 3, frozen=1)
    b = adc_ops.core_states(a, (0,), 4)
    assert len(b.E) == 4 and not b.truncated_multiplet
    assert b.window_sizes == (6, 28)
    assert_array_equal(b.guard_rank_check['observed'], [[0, 3], [3, 4], [4, 28]])
    expected = radc_cvs.independent(mf, 'ee').energy
    assert_allclose(np.r_[b.E, b.guard_energies], expected[:28], atol=1.e-10, rtol=0.)
    assert expected[28]-expected[27] > 1.e-5


def test_restarted_symmetric_path(monkeypatch):
    mf = radc_cvs.reference(bench.electronic.WATER, '6-31+G*')
    val = adc_ee.solve(mf, 2, frozen=1)
    expected = adc_ee.solve(mf, 4, ncvs=1)

    def forbidden(*args, **kw):
        raise AssertionError('large core problem used dense assembly')

    monkeypatch.setattr(_adc_symmetric, 'dense_block', forbidden)
    b = adc_ops.core_states(val, (0,), 3)
    assert b.dimension == 1173 and b.guard_rank_check['complete']
    assert_allclose(np.r_[b.E, b.next_energy], expected.E, atol=1.e-9, rtol=0.)
    assert max(np.r_[b.residual, b.guard_residuals]) < 1.e-9
