"""Independent assignment, subspace and spectrum checks for CIS homing."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks import adc_cis_homing as controls
from benchmarks import adc_cis_homing_orca as orca
from benchmarks import adc_rootwise_orca, radc_triplet
from electrolites import adc_cis_homing as h
from electrolites import adc_ee


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical', 'singlet_core', 'triplet_core'])
@pytest.mark.parametrize('fit', [True, False])
def test_determinants_and_ao_response(mode, fit):
    row = controls.tiny(mode, fit)
    assert row['gap'] > .8 and row['gap'] < row['exact_gap']


@pytest.mark.parametrize('mode', ['singlet_core', 'triplet_core'])
@pytest.mark.parametrize('corr,both', [(False, True), (True, False), (True, True)])
def test_nonprefix_core(mode, corr, both):
    solver = adc_ee.Rootwise(method='lanczos') if both else 'lanczos'
    row = controls.tiny(mode, False, solver=solver, corr=corr, both=both)
    assert row['gap'] > .8


@pytest.mark.parametrize('solver', ['auto', 'rootwise', 'lanczos'])
def test_whole_pi_pair_and_rotations(solver):
    mf = radc_triplet.reference('lih')
    obj = h.select(mf, [2, 1, 0], nroots=2, solver=solver)
    assert obj.cis_groups == obj.matches == ((1, 2), (0,))
    assert_array_equal(obj.indices, [1, 2, 0])
    assert_array_equal(obj.adc.rank_check['observed'][-1], [1, 3])
    assert obj.windows[-1].attempts == (2, 3)
    assert np.all(np.diff(obj.adc.E) >= 0)
    assert abs(np.diff(obj.adc.E)[1]) < 1.e-11
    gram = h._coordinates(obj.adc, False)[1]
    assert_allclose(gram, np.eye(3), atol=1.e-11, rtol=0.)
    assert np.max(abs(obj.adc.U.T @ obj.adc.U-gram)) > 1.e-3
    c = obj.cis_vectors.copy()
    rng = np.random.default_rng(35)
    obj.adc.U[:, 1:] = obj.adc.U[:, 1:] @ np.linalg.qr(rng.normal(size=(2, 2)))[0]
    c[:, 1:3] = c[:, 1:3] @ np.linalg.qr(rng.normal(size=(2, 2)))[0]
    window, _ = h._window(obj.adc, False, c, obj.cis_groups, 1.e-8)
    expected = obj.windows[-1]
    assert window.assignment == expected.assignment and window.resolved
    assert_allclose(window.scores, expected.scores, atol=1.e-13, rtol=0.)
    assert_allclose(window.tail, expected.tail, atol=1.e-13, rtol=0.)


def test_global_assignment_and_tail():
    # Both rows prefer column zero. The best admissible injective assignment
    # gives it to row one even though its individual score is smaller.
    scores = np.array([[.44, .41, .01], [.43, .04, .39]])
    ranks, sizes = [1, 1], [1, 1, 1]
    args = (scores, np.zeros(3), np.array([.14, .14]), ranks, sizes, 6, 1.e-8)
    chosen, lower, upper, ok = h._assign(*args)
    assert ok and chosen == (1, 0)
    assert_allclose([lower, upper], [.84, .83], atol=1.e-14)
    # At the previous window an unseen choice can still win.
    before = h._assign(scores[:, :2], np.zeros(2), [.15, .53], ranks, sizes[:2], 7, 1.e-8)
    assert not before[-1] and before[2] >= .97
    # Nonzero residual ambiguity prevents a premature match.
    assert not h._assign(scores, np.full(3, .01), *args[2:])[-1]


@pytest.mark.parametrize('scores,sizes,remaining', [
    ([[.5, .5]], [1, 1], 0), ([[.8]], [2], 0), ([[0.]], [1], 0),
    ([[.2]], [1], 1), ([[.5], [.4]], [1], 1)])
def test_ambiguous_or_inadmissible(scores, sizes, remaining):
    scores = np.array(scores)
    outcome = h._assign(scores, np.zeros(len(sizes)), 1.-scores.sum(axis=1), [1]*len(scores),
                        sizes, remaining, 1.e-8)
    assert not outcome[-1]


def _fake(v, energy, margin):
    n = v.shape[1]
    ranges = np.column_stack((np.arange(n), np.arange(n)+1))
    bounds = energy[:n, None]+np.array([-margin, margin])
    report = dict(complete=True, order=np.arange(n), expected=ranges, observed=ranges, bounds=bounds)
    residual = np.linalg.norm((energy[:, None]-energy[None, :n])*v, axis=0)
    return SimpleNamespace(U=v, E=energy[:n], residual=residual, rank_check=report,
                           window_sizes=(n,), _adc_es=SimpleNamespace(mo_energy_a=True),
                           _nocc=(1, 1), _nvir=(2, 1))


@pytest.mark.parametrize('n', [1, 2, 3, 4, 5])
def test_rigorous_bounds_for_inexact_ritz_vectors(n):
    rng = np.random.default_rng(n)
    e = np.arange(5, dtype=float)+.4
    c = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    x = np.eye(5)[:, :n]+1.e-5*rng.normal(size=(5, n))
    x *= np.linspace(.85, 1.1, n)
    groups = ((0,), (2,))
    win, _ = h._window(_fake(x, e, .2), False, c, groups, 1.e-8)
    exact = np.zeros((2, 5))
    exact[:, :3] = c[:, [0, 2]].T**2
    assert np.all(abs(exact[:, :n]-win.scores) <= win.errors+1.e-15)
    assert np.all(exact[:, n:].sum(axis=1) <= win.tail+1.e-15)
    if n == 5:
        assert_array_equal(win.tail, 0.)
    bad = _fake(x, e, .2)
    bad.rank_check['complete'] = False
    with pytest.raises(RuntimeError, match='incomplete'):
        h._window(bad, False, c, groups, 1.e-8)
    bad = _fake(x*0., e, .2)
    with pytest.raises(RuntimeError, match='dependent'):
        h._window(bad, False, c, groups, 1.e-8)


def test_growth_for_missing_target_and_cap():
    mf = radc_triplet.reference('water')
    one = h.select(mf, [1], nroots=1, max_roots=3)
    assert one.matches == ((1,),)
    assert [w.resolved for w in one.windows] == [False, True]
    assert one.windows[0].tail[0] > .9
    with pytest.raises(RuntimeError, match='assignment unresolved'):
        h.select(mf, [1], nroots=1, max_roots=1)
    with pytest.raises(ValueError, match='smaller than'):
        h.select(mf, [10])
    with pytest.raises(RuntimeError, match='spectral ranks'):
        h.select(radc_triplet.reference('lih'), [1], nroots=2, max_roots=2)


@pytest.mark.parametrize('targets', [(), [0, 0], [False], [-1], [2.], None, [[0]]])
def test_bad_targets(targets):
    with pytest.raises(ValueError, match='CIS indices'):
        h.select(None, targets)


@pytest.mark.parametrize('kw', [dict(assignment_tol=0), dict(assignment_tol=np.inf),
                                dict(verify_count=False), dict(nroots=True), dict(nroots=-1)])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        h.select(None, **kw)


def test_complex_message_requires_exact_echo():
    block = ('Iter    Delta-E          Residual       Time\n'
             '  0   0.123   0.987  0.11\n  --- complex eigenvalues and eigenvectors\n'
             '  0   0.123   0.987  0.11\n'
             '  1   0.001   0.000  0.10\n  --- The EOM iterations have converged ---\n')
    row = adc_rootwise_orca._batch(block)
    assert row['steps'] == 2 and row['complex_echoes'] == [1]
    with pytest.raises(ValueError, match='repeated'):
        adc_rootwise_orca._batch(block.replace('.987', '.986', 1))
    with pytest.raises(ValueError, match='repeated'):
        adc_rootwise_orca._batch(block.replace('complex eigenvalues', 'another message'))


def test_orca_targets_and_sorted_properties():
    cases = orca.archive()
    assert orca.audit(cases) == dict(standalone=4, count=42, complete=41,
                                    reordered=12, nonprefix=12, zero_exit_abort=1)
    assert orca.ranks(cases, 'methanal/on') == [[1], [3], [4]]
    assert orca.ranks(cases, 'methanal/nohoming') == [[1], [2], [3]]
    assert orca.ranks(cases, 'methanal/on_n5') == [[1], [3], [4], [5], [2]]
    assert orca.ranks(cases, 'methanal/init3') == [[1], [3], [2]]
    assert orca.ranks(cases, 'methanal/init8') == [[1], [3], [2]]
    assert orca.ranks(cases, 'methanal/init9') == [[1], [3], [4]]
    assert orca.ranks(cases, 'methanal/lan_long') == [[1], [3], [4]]
    assert cases['methanal/lan_long']['batches'][0]['steps'] > 150
    assert orca.ranks(cases, 'co/on') == [[3], [1, 2], [1, 2]]
    assert cases['co/on']['final_index'] == 2
    assert cases['co/on']['batches'][0]['complex_echoes']
    bad = cases['methanal/lan']
    assert not bad['exit'] and not bad['normal'] and bad['batches'][0]['status'] == 'limit'
    assert 'ev' not in bad and 'left_right' not in bad
    with pytest.raises(ValueError, match='incomplete'):
        orca.ranks(cases, 'methanal/lan')


@pytest.mark.parametrize('name,field,value', [('co/cis', 'residual', 1.e-4),
                                              ('co/on', 'printed_order', [1, 2, 3]),
                                              ('methanal/init3', 'printed_order', [1, 2, 3]),
                                              ('co/on', 'final_index', 0),
                                              ('co/init3', 'cis_guess', 3),
                                              ('water/on', 'homing', 'off'),
                                              ('methanal/lan', 'converged', True)])
def test_bad_archive(name, field, value):
    cases = orca.archive()
    cases[name][field] = value
    with pytest.raises(ValueError):
        orca.audit(cases)


def test_additional_edge_count():
    # With the chosen broad margin the second state lies outside the
    # first enclosure, but within two more margins of its upper edge.
    mf = radc_triplet.reference('water')
    a = adc_ee.solve(mf, 3)
    margin = (a.E[1]-a.E[0])/2.5
    selection = h.select(mf, [0], nroots=1, margin=margin)
    assert selection.windows[0].edge_count == 2
    assert not selection.windows[0].resolved
    assert len(selection.adc.E) >= 2
