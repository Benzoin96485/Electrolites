"""End-to-end selection replay and guards, using fresh SCFs at every geometry."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import (
    Selection, SelectionError, _Decisions, _align, _union_mask, evaluate,
    probe_pairs, promote_pairs,
)


def driver(mol, cls=LocalDLPNO, **options):
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged
    return cls(mf, E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150,
               T_CUT_ITER=0., lmo_cut=1.e-6, pao_cut=1.e-6, **options)


def hydrogen(dx, cls=LocalDLPNO):
    # Second occupation at x = 1.4 bohr is ~0.00158541. The positive
    # displacement loses a CC PNO and the negative displacement keeps it.
    mol = gto.M(atom=[('H', (0, 0, 0)), ('H', (0, 0, 1.4+dx))],
                basis='6-31g', unit='Bohr', verbose=0)
    return driver(mol, cls, triples=None, frozen_core=False, MIN_PNOS=1,
                  T_CUT_PNO_DIAG_SCALE=1., T_CUT_TRACE=0., T_CUT_ENERGY=0.,
                  T_CUT_PNO=.00158537)


def water(triples, cls=LocalDLPNO):
    mol = gto.M(atom='O 0 0 0; H 0 .76 .59; H .07 -.75 .57', basis='6-31g', verbose=0)
    return driver(mol, cls, triples=triples)


def test_rank_crossing_gradient_and_curvature(tmp_path):
    base = hydrogen(0.)
    center = evaluate(base, gradient=True)
    assert not base.e and not hasattr(base, 'orb')
    assert base.kernel() == pytest.approx(center.energy, abs=1.e-11)
    path = tmp_path/'center.json'
    center.selection.save(path)
    ref = Selection.load(path)
    assert ref == center.selection
    # Choose a step that resolves energy curvature above the SCF noise floor.
    h = 5.e-4
    minus = evaluate(hydrogen(-h), ref, gradient=True)
    plus = evaluate(hydrogen(h), ref, gradient=True)
    dynamic = evaluate(hydrogen(h), ref, refresh=True)
    assert not minus.changes
    assert plus.changes == dynamic.changes == ('pno_cc/0,0',)
    assert abs(dynamic.energy - plus.energy) > 1.e-5
    assert dynamic.energy == pytest.approx(hydrogen(h).kernel(), abs=1.e-11)
    assert plus.energy == pytest.approx(evaluate(hydrogen(h), ref).energy, abs=1.e-11)
    assert (plus.energy-minus.energy)/(2*h) == pytest.approx(center.gradient[1, 2], abs=1.e-7)
    dg = (plus.gradient[1, 2]-minus.gradient[1, 2])/(2*h)
    dd = ((plus.energy-center.energy)+(minus.energy-center.energy))/h**2
    assert dg == pytest.approx(dd, abs=2.e-5)
    assert ref == Selection.load(path)


@pytest.mark.parametrize('level', ['mp2', 't0', 't1'])
def test_energy_snapshot_replays_in_checkpointed_adjoint(level):
    base = water(None if level == 'mp2' else level)
    if level == 'mp2':
        base.stop_after = 'mp2'
    center = evaluate(base)
    assert base.kernel() == pytest.approx(center.energy, abs=1.e-10)
    other = water(None if level == 'mp2' else level)
    if level == 'mp2':
        other.stop_after = 'mp2'
    result = evaluate(other, center.selection, gradient=True, tracking='match',
                      gradient_options=dict(checkpoint_pnos=True))
    assert min(result.min_overlap, result.min_subspace_overlap) > .99999
    assert result.energy == pytest.approx(center.energy, abs=1.e-10)
    assert np.isfinite(result.gradient).all()
    if level != 'mp2':
        np.testing.assert_allclose(result.gradient, other.nuc_grad_method().kernel(),
                                   rtol=0., atol=2.e-8)


def test_incompatible_reference_and_missing_decisions_fail_closed(tmp_path):
    center = evaluate(hydrogen(0.))
    with pytest.raises(SelectionError, match='settings'):
        evaluate(water('t1'), center.selection)
    with pytest.raises(SelectionError, match='overlap'):
        evaluate(hydrogen(.7), center.selection)
    with pytest.raises(ValueError, match='overlap'):
        evaluate(hydrogen(0.), center.selection, min_overlap=0.)
    used = hydrogen(0.)
    used.kernel()
    with pytest.raises(ValueError, match='fresh'):
        evaluate(used, center.selection)
    path = tmp_path/'broken.json'
    center.selection.save(path)
    data = json.loads(path.read_text())
    del data['choices']['pno_cc/0,0']
    path.write_text(json.dumps(data))
    with pytest.raises(SelectionError, match='No reference choice'):
        evaluate(hydrogen(0.), Selection.load(path))
    path.write_text('{"version": 999}')
    with pytest.raises(SelectionError, match='unsupported'):
        Selection.load(path)


def test_signed_assignment_and_rank_guards():
    c = np.eye(3)[:, [2, 0, 1]] * [-1., 1., -1.]
    aligned, score = _align(c, c, .98)
    np.testing.assert_array_equal(aligned, np.eye(3))
    assert score == 1.
    with pytest.raises(SelectionError, match='overlap'):
        _align(c*.97, c, .98)
    decisions = _Decisions({'rank/0,1': 2}, True)
    with pytest.raises(SelectionError, match='unavailable'):
        decisions.rank('rank', (0, 1), 1, np.array([1.]))
    with pytest.raises(SelectionError, match='degenerate'):
        decisions.rank('rank', (0, 1), 1, np.array([1., .1, .1]))
    decisions = _Decisions({'pivots/0,1': [0, 1]}, True)
    with pytest.raises(SelectionError, match='dependent'):
        decisions.pivots([0, 1], [0], np.ones((2, 2)))
    with pytest.raises(SelectionError, match='not visited'):
        _Decisions({'extra': 1}, True).finish()


@pytest.fixture
def gpu_driver():
    cp = pytest.importorskip('cupy')
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip('CUDA device required')
    from electrolites.dlpno.local_gpu import LocalGPUDLPNO
    return LocalGPUDLPNO


def test_local_gpu_rank_replay(gpu_driver):
    center = evaluate(hydrogen(0.))
    expected = evaluate(hydrogen(1.e-4), center.selection)
    actual = evaluate(hydrogen(1.e-4, gpu_driver), center.selection)
    assert actual.energy == pytest.approx(expected.energy, abs=1.e-9)
    assert 'pno_cc/0,0' in actual.changes
    lower = evaluate(hydrogen(.0005)).selection
    probe = evaluate(hydrogen(0., gpu_driver), lower)
    enlarged = lower.common_ranks(probe)
    assert enlarged != lower
    assert evaluate(hydrogen(0.), enlarged).energy == pytest.approx(center.energy, abs=1.e-9)
    with pytest.raises(NotImplementedError, match='CPU'):
        evaluate(water('t1', gpu_driver), t0_width=.1)
    ref = evaluate(water('t1'))
    gpu = evaluate(water('t1', gpu_driver), ref.selection)
    assert gpu.energy == pytest.approx(ref.energy, abs=1.e-9)
    back = evaluate(water('t1'), gpu.selection, gradient=True)
    assert back.energy == pytest.approx(gpu.energy, abs=1.e-9)
    device = evaluate(water('t1', gpu_driver), ref.selection, gradient=True,
                      gradient_options=dict(backend='cupy', checkpoint_pnos=True,
                                            triples_backend='cupy'))
    np.testing.assert_allclose(device.gradient, back.gradient, rtol=0., atol=2.e-8)


def test_polish_fallback_and_nonlocal_reference(monkeypatch):
    from electrolites.dlpno import selection
    from electrolites.dlpno.reference_cpu import _BoysPolishingError

    center = evaluate(water('t1'))

    def fail(*args, **kwargs):
        raise _BoysPolishingError('outside the local stationary basin')

    monkeypatch.setattr(selection, 'stationary_boys', fail)
    other = evaluate(water('t1'), center.selection)
    assert other.energy == pytest.approx(center.energy, abs=1.e-9)
    with pytest.raises(NotImplementedError, match='dense screening'):
        evaluate(driver(water('t1').mol, dipole_tail_options={}))


def test_frozen_maps_and_fock_masks():
    from electrolites.dlpno.setup import mp2_coupled, triples_coupled
    from types import SimpleNamespace

    recorded = {'atoms': [[0, 2], [1]], 'mp2': [[True, False], [False, True]],
                'triples': [[True, True], [True, True]]}
    selection = _Decisions(recorded, True)
    result = selection.indices('atoms', [[1], [0]], 3)
    assert [row.tolist() for row in result] == recorded['atoms']
    selection.mp2 = selection.mask('mp2', np.ones((2, 2)))
    selection.triples = selection.mask('triples', np.zeros((2, 2)))
    state = SimpleNamespace(_selection=selection)
    assert not mp2_coupled(state, 0, 1, 1.)
    assert triples_coupled(state, 0, 1, 0.)
    assert selection.finish() == ('atoms', 'mp2', 'triples')


def test_t0_crossing_in_iterative_triples():
    # Boundary of a T0 triplet in the middle of the three TNO passes.
    mol = water('t1').mol

    def at(h):
        xyz = mol.atom_coords()
        xyz[1, 1] += h
        return driver(mol.set_geom_(xyz, unit='Bohr', inplace=False), triples='t1',
                      MIN_TNOS=1, T_CUT_TNO=5.4028e-6)

    center = evaluate(at(0.), gradient=True, gradient_options=dict(checkpoint_pnos=True))
    h = .0005
    minus = evaluate(at(-h), center.selection)
    plus = evaluate(at(h), center.selection)
    assert any(k.startswith('tno_t0/') for k in minus.changes)
    assert abs(minus.energy-evaluate(at(-h), center.selection, refresh=True).energy) > 1.e-9
    assert (plus.energy-minus.energy)/(2*h) == pytest.approx(center.gradient[1, 1], abs=2.e-7)


def test_common_ranks_uses_conditional_proposals(tmp_path):
    h = .0005
    # The center starts on the lower-rank side of the crossing.
    ref = evaluate(hydrogen(h)).selection
    left = evaluate(hydrogen(0.), ref)
    right = evaluate(hydrogen(2*h), ref)
    assert left.rank_increases == (('pno_cc/0,0', 2),)
    assert not right.rank_increases
    common = ref.common_ranks(left, right)
    assert common == ref.common_ranks(right, left, left)
    assert common != ref
    assert ref.common_ranks(right) == ref
    path = tmp_path/'common.json'
    common.save(path)
    assert Selection.load(path) == common
    center = evaluate(hydrogen(h), common, gradient=True)
    lo, hi = [evaluate(hydrogen(x), common) for x in (0., 2*h)]
    assert common.common_ranks(lo, center, hi) == common
    assert lo.energy == pytest.approx(hydrogen(0.).kernel(), abs=1.e-11)
    assert abs(lo.energy-left.energy) > 1.e-5
    assert (hi.energy-lo.energy)/(2*h) == pytest.approx(center.gradient[1, 2], abs=1.e-7)
    with pytest.raises(ValueError, match='probe'):
        ref.common_ranks()
    for unrelated in (evaluate(hydrogen(0.)), evaluate(hydrogen(h), ref, refresh=True), lo):
        with pytest.raises(SelectionError, match='same reference'):
            ref.common_ranks(left, unrelated)


def test_t0_window_nested_ranks_and_guards():
    from electrolites.dlpno.tno_window import interpolate, window

    occ = np.array([3., 1.1, 1., .98, .9, .4])
    low, weights = window(occ, 1., 1, .1)
    assert low == 2
    assert len(weights) == 2 and weights[0] == .5 and 0. < weights[1] < .5
    branches = [(weights[0], 3, 0), (weights[1], 4, 0)]
    assert interpolate(4., branches, lambda x, e: x**2) == pytest.approx(4.+5.*.5+7.*weights[1])
    assert window(occ, 1., 4, .1) == (4, [])
    assert window(occ, 1., 100, .1) == (len(occ), [])
    with pytest.raises(ValueError, match='degenerate'):
        window(np.array([2., 1., 1.]), 1., 1, .1)
    with pytest.raises(ValueError, match='t0_width'):
        evaluate(water('t0'), t0_width=float('nan'))
    with pytest.raises(NotImplementedError, match='CPU'):
        evaluate(hydrogen(0.), t0_width=.1)
    with pytest.raises(NotImplementedError, match='PNO'):
        evaluate(water('t0'), t0_width=.1, gradient=True,
                 gradient_options=dict(checkpoint_pnos=True))


@pytest.mark.parametrize('level,checkpoint', [('t0', False), ('t1', True)])
def test_t0_window_occupation_response(level, checkpoint):
    mol = water(level).mol

    def at(h):
        xyz = mol.atom_coords()
        xyz[1, 1] += h
        return driver(mol.set_geom_(xyz, unit='Bohr', inplace=False), triples=level,
                      MIN_TNOS=1, T_CUT_TNO=5.4028e-6)

    width = .1
    hard = evaluate(at(0.), gradient=True)
    center = evaluate(at(0.), gradient=True, t0_width=width,
                      gradient_options=dict(checkpoint_triples=checkpoint))
    assert abs(center.gradient[1, 1]-hard.gradient[1, 1]) > 1.e-4
    assert evaluate(at(0.), t0_width=width).energy == pytest.approx(center.energy, abs=1.e-10)
    with pytest.raises(SelectionError, match='settings'):
        evaluate(at(0.), center.selection)
    h = .0005
    lo, hi = [evaluate(at(s*h), center.selection, t0_width=width) for s in (-1, 1)]
    assert any(k.startswith('tno_t0/') for k in lo.changes)
    assert (hi.energy-lo.energy)/(2*h) == pytest.approx(center.gradient[1, 1], abs=2.e-7)


def test_t0_window_outside_transition_keeps_hard_energy():
    plain = evaluate(water('t0'))
    smooth = evaluate(water('t0'), t0_width=1.e-8)
    assert smooth.energy == pytest.approx(plain.energy, abs=1.e-11)


@pytest.fixture
def pair_driver():
    mol = water('t1').mol

    def at(delta, cls=LocalDLPNO):
        xyz = mol.atom_coords()
        xyz[1, 1] += delta
        moved = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        # Put pair (0, 1) just below the strong-pair cutoff at the center.
        return driver(moved, cls, triples='t1', T_CUT_PAIRS=.0065375)

    return at


def test_promote_rebuilds_triples_and_replays_gradient(pair_driver, tmp_path):
    h = .0005
    base = pair_driver(0.)
    ref = evaluate(base).selection
    left, right = (probe_pairs(pair_driver(t), ref) for t in (-h, h))
    assert left.promotions() == ()
    assert right.promotions() == ((0, 1),)
    assert probe_pairs(base, ref).promotions(.0001) == right.promotions()
    noop = promote_pairs(base, ref, left)
    assert not noop.promoted_pairs
    assert noop.selection._decode()['choices'] == ref._decode()['choices']
    common = promote_pairs(base, ref, right, left)
    assert common.promoted_pairs == ((0, 1),)
    assert 'pairs/strong' in common.changes
    before = ref._decode()['choices']
    after = common.selection._decode()['choices']
    assert sum(after['pairs/strong']) == sum(before['pairs/strong']) + 2
    assert not any(before['triples/keep'])
    assert sum(after['triples/keep']) == 2
    assert base.opt['T_CUT_PAIRS'] == .0065375 and not base.e
    buffered = promote_pairs(base, ref, margin=.0001)
    assert buffered.promoted_pairs == common.promoted_pairs
    assert buffered.energy == pytest.approx(common.energy, abs=1.e-10)
    path = tmp_path / 'common.json'
    common.selection.save(path)
    branch = Selection.load(path)
    assert not promote_pairs(base, branch, margin=.0001).promoted_pairs
    g = evaluate(base, branch, gradient=True, gradient_options=dict(checkpoint_pnos=True))
    assert g.energy == pytest.approx(common.energy, abs=1.e-10)
    minus, plus = (evaluate(pair_driver(t), branch) for t in (-h, h))
    for point in (g, minus, plus):
        assert point.selection._decode()['choices'] == after
    fd = (plus.energy - minus.energy) / (2*h)
    assert abs(fd - g.gradient[1, 1]) < 2.e-7
    assert evaluate(base, branch, refresh=True).energy == pytest.approx(noop.energy, abs=1.e-10)


def test_pair_probe_guards(pair_driver):
    base = pair_driver(0.)
    ref = evaluate(base).selection
    moved = pair_driver(.0005)
    point = probe_pairs(moved, ref)
    for invalid in (-.01, 1., float('nan')):
        with pytest.raises(ValueError, match='margin'):
            promote_pairs(base, ref, point, margin=invalid)
    with pytest.raises(ValueError, match='at least one'):
        promote_pairs(base, ref)
    with pytest.raises(SelectionError, match='reference geometry'):
        promote_pairs(moved, ref, point)
    other = evaluate(moved).selection
    for bad in (replace(point, _reference=other), replace(point, cutoff=1.)):
        with pytest.raises(SelectionError, match='same reference'):
            promote_pairs(base, ref, bad)
    for bad in (replace(point, min_overlap=.7), replace(point, min_subspace_overlap=.7)):
        with pytest.raises(SelectionError, match='overlap'):
            promote_pairs(base, ref, bad)
    with pytest.raises(SelectionError, match='labels'):
        promote_pairs(base, ref, replace(point, pairs=point.pairs[::-1]))
    with pytest.raises(SelectionError, match='settings'):
        probe_pairs(water('t1'), ref)
    base.stop_after = 'mp2'
    with pytest.raises(ValueError, match='CC driver'):
        probe_pairs(base, ref)


def test_pair_union_uses_both_directions_and_never_demotes():
    labels = ((0, 0), (0, 1), (1, 0), (1, 2), (2, 1))
    old = [True, False, False, True, True]
    mask, added = _union_mask(labels, old, [(0., .99, -1., .1, .1)], 1.)
    assert all(mask) and added == ((0, 1),)
    with pytest.raises(SelectionError, match='reverse'):
        _union_mask(labels[:-1], old[:-1], [], 1.)
    with pytest.raises(SelectionError, match='energies'):
        _union_mask(labels, old, [(np.nan,) * len(old)], 1.)


def test_gpu_pair_promotion_matches_cpu(pair_driver, gpu_driver):
    ref = evaluate(pair_driver(0.)).selection

    def sample(cls):
        point = probe_pairs(pair_driver(.0005, cls), ref)
        return promote_pairs(pair_driver(0., cls), ref, point)

    host, device = sample(LocalDLPNO), sample(gpu_driver)
    assert device.promoted_pairs == host.promoted_pairs == ((0, 1),)
    assert device.energy == pytest.approx(host.energy, abs=1.e-9)
    cpu = evaluate(pair_driver(0.), host.selection, gradient=True)
    gpu = evaluate(pair_driver(0., gpu_driver), device.selection, gradient=True,
                   gradient_options=dict(backend='cupy', checkpoint_pnos=True, triples_backend='cupy'))
    np.testing.assert_allclose(gpu.gradient, cpu.gradient, rtol=0., atol=2.e-8)


@pytest.mark.parametrize('criterion', ('occupation', 'trace', 'energy', 'combined'))
def test_cc_rank_window_includes_weight_response(criterion):
    from electrolites.dlpno.pno_window import cc_pno_weight, interpolate_cc_pno

    def at(t):
        obj = hydrogen(t)
        if criterion != 'occupation':
            # Set one or both retained-fraction criteria near equality for
            # rank one, with the occupation criterion inactive.
            obj.opt.update(T_CUT_PNO=.1,
                           T_CUT_TRACE=.73835 if criterion in ('trace', 'combined') else 0.,
                           T_CUT_ENERGY=.72240 if criterion in ('energy', 'combined') else 0.)
        return obj

    obj = at(0.)
    ref = evaluate(obj).selection
    h = 5.e-6
    options = dict(reference=ref, pair=(0, 0), low=1, width=.02)
    point = interpolate_cc_pno(obj, gradient=True, **options)
    assert not obj.e and not hasattr(obj, 'orb')
    assert .4 < point.weight.value < .85
    assert abs(point.high_energy - point.low_energy) > 1.e-5
    assert abs(point.weight.gradient[1, 2]) > 1.
    w = cc_pno_weight(obj, **options)
    assert point.weight.value == pytest.approx(w.value, abs=1.e-9)
    left, right = (interpolate_cc_pno(at(t), **options) for t in (-h, h))
    assert abs((right.energy-left.energy)/(2*h) - point.gradient[1, 2]) < 3.e-7
    assert abs((right.weight.value-left.weight.value)/(2*h) - point.weight.gradient[1, 2]) < 5.e-5
    np.testing.assert_allclose(point.gradient.sum(axis=0), 0., atol=1.e-9)


def test_cc_rank_window_edges_and_guards():
    from electrolites.dlpno.pno_window import cc_pno_weight, interpolate_cc_pno

    obj = hydrogen(0.)
    ref = evaluate(obj).selection
    for t, expected in ((-.005, 1.), (.005, 0.)):
        z = interpolate_cc_pno(hydrogen(t), ref, (0, 0), 1, width=.001, gradient=True)
        assert z.weight.value == expected
        assert (z.low_energy is None) == bool(expected)
        assert (z.high_energy is None) != bool(expected)
        hard = evaluate(hydrogen(t), ref, gradient=True, refresh=True)
        assert z.energy == pytest.approx(hard.energy, abs=1.e-10)
        np.testing.assert_allclose(z.gradient, hard.gradient, atol=1.e-9, rtol=0.)
    for bad in (-1., 0., 1., np.nan):
        with pytest.raises(ValueError, match='width'):
            cc_pno_weight(obj, ref, (0, 0), 1, width=bad)
    with pytest.raises(SelectionError, match='target pair'):
        cc_pno_weight(obj, ref, (0, 1), 1, width=.1)
    with pytest.raises(ValueError, match='integer pair'):
        cc_pno_weight(obj, ref, (1, 0), 1, width=.1)
    with pytest.raises(SelectionError, match='target pair'):
        cc_pno_weight(obj, ref, (0, 0), 3, width=.1)


def test_same_rank_pao_candidates_need_to_work_everywhere():
    from electrolites.dlpno.pao_stencil import _common_columns

    # Both rank-two candidate sets work at the center, one is nearly
    # singular at a neighbor. S is a normalized Gram matrix.
    def metric(x):
        a = np.array([[1., 0.], [np.cos(x), np.sin(x)], [0., 1.]])
        return a @ a.T

    blocks = [metric(.6), metric(1.e-7)]
    proposed, before, after = _common_columns(blocks, (0, 1, 2), [0, 1], 1.e-8, 1.e-6)
    assert proposed == [0, 2] and before < 1.e-12 and after > .99
    with pytest.raises(SelectionError, match='same-rank'):
        _common_columns(blocks, (0, 1, 2), [0, 1, 2], 1.e-8, 1.e-6)


def test_common_pivots_replay_whole_water_stencil():
    from electrolites.dlpno.pao_stencil import common_pivots

    m = water('t1').mol

    def at(delta):
        x = m.atom_coords()
        x[1, 1] += delta
        return driver(m.set_geom_(x, unit='Bohr', inplace=False), triples='t1')

    c = at(0.)
    ref = evaluate(c).selection
    d = ref._decode()
    key = next(k for k in d['choices'] if k.startswith('pivots/'))
    d['choices'][key] = list(range(len(d['choices'][key])))
    poor = Selection(json.dumps(d))
    h = .0001
    left, right = at(-h), at(h)
    result = common_pivots(c, poor, left, right, minimum=.1)
    assert result.changed == (key,)
    assert result.worst_before < .1 < result.worst_after
    assert result.selection._decode()['choices'] == ref._decode()['choices']
    noop = common_pivots(c, result.selection, right, left, minimum=.1)
    assert not noop.changed and noop.selection == result.selection
    g = evaluate(c, result.selection, gradient=True)
    fd = (evaluate(right, result.selection).energy-evaluate(left, result.selection).energy)/(2*h)
    assert abs(fd-g.gradient[1, 1]) < 2.e-7
    with pytest.raises(ValueError, match='minimum'):
        common_pivots(c, ref, left, minimum=0.)
    with pytest.raises(SelectionError, match='First driver'):
        common_pivots(left, ref, c)
    with pytest.raises(SelectionError, match='settings'):
        common_pivots(c, ref, hydrogen(0.))


def test_gpu_pno_window_and_pivot_plan(gpu_driver):
    from electrolites.dlpno.pao_stencil import common_pivots
    from electrolites.dlpno.pno_window import interpolate_cc_pno

    ref = evaluate(hydrogen(0.)).selection
    plan = common_pivots(hydrogen(0., gpu_driver), ref, hydrogen(.0002, gpu_driver))
    assert plan.selection == ref
    args = dict(reference=ref, pair=(0, 0), low=1, width=.02)
    gpu = interpolate_cc_pno(hydrogen(0., gpu_driver), **args)
    cpu = interpolate_cc_pno(hydrogen(0.), **args)
    assert abs(gpu.energy-cpu.energy) < 1.e-9
    assert abs(gpu.weight.value-cpu.weight.value) < 1.e-7


def test_cc_rank_window_t1_off_diagonal_pair():
    from electrolites.dlpno.pno_window import interpolate_cc_pno

    mol = water('t1').mol

    def at(dx):
        xyz = mol.atom_coords()
        xyz[1, 1] += dx
        displaced = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        # Place the sixth occupation of pair (0, 1) inside the window.
        return driver(displaced, triples='t1', T_CUT_TRACE=0., T_CUT_ENERGY=0.,
                      T_CUT_PNO=8.5734e-6, MIN_PNOS=1)

    center = at(0.)
    ref = evaluate(center).selection
    options = dict(reference=ref, pair=(0, 1), low=5, width=.05)
    mixed = interpolate_cc_pno(center, gradient=True, **options)
    assert .4 < mixed.weight.value < .6
    assert abs(mixed.high_energy - mixed.low_energy) > 1.e-8
    h = 1.e-5
    left, right = (interpolate_cc_pno(at(x), **options) for x in (-h, h))
    fd = (right.energy-left.energy)/(2*h)
    assert abs(fd-mixed.gradient[1, 1]) < 3.e-7
    assert abs((mixed.high_energy-mixed.low_energy)*mixed.weight.gradient[1, 1]) > 1.e-6


def test_cc_rank_window_requires_isolated_orbital():
    from types import SimpleNamespace

    from electrolites.dlpno.pno_window import _scores

    opt = dict(T_CUT_PNO=.01, MIN_PNOS=1, T_CUT_TRACE=0., T_CUT_ENERGY=0.)
    pair = (0, 1)
    state = SimpleNamespace(opt=opt, ncore_scale=0, pl=SimpleNamespace(ij={pair: 0}),
                            K=[np.eye(3)], T=[np.diag([1., .25, .25])])
    # Either the lower or upper retained subspace would split a doublet.
    for low in (1, 2):
        with pytest.raises(SelectionError, match='degenerate'):
            _scores(state, pair, low)
    with pytest.raises(SelectionError, match='outside'):
        _scores(state, pair, 3)
    state.opt['T_CUT_PNO'] = 0.
    with pytest.raises(ValueError, match='positive finite'):
        _scores(state, pair, 1)


def mp2_edge(dx, cls=LocalDLPNO, criterion='occupation'):
    obj = hydrogen(dx, cls)
    # At low=2 the MP2 energy test still uses just the leading orbital.
    obj.opt.update(T_CUT_PNO_MP2=.00158537 if criterion == 'occupation' else .1,
                   T_CUT_TRACE_MP2=.73834729 if criterion == 'trace' else 0.,
                   T_CUT_ENERGY_MP2=.72239666 if criterion == 'energy' else 0.)
    return obj


@pytest.mark.parametrize('criterion,low', [('occupation', 1), ('trace', 1), ('energy', 2)])
def test_mp2_weight_matches_rank_test_and_derivative(criterion, low):
    from electrolites.dlpno.pno_window import mp2_pno_weight

    def at(x):
        return mp2_edge(x, criterion=criterion)

    center = at(0.)
    ref = evaluate(center).selection
    opts = dict(reference=ref, pair=(0, 0), low=low, width=.02)
    w = mp2_pno_weight(center, gradient=True, **opts)
    assert abs(w.value-.5) < .003
    assert len(w.margins) == (1 if criterion == 'occupation' else 2)
    h = 1.e-5
    a, b = (mp2_pno_weight(at(x), **opts) for x in (-h, h))
    assert abs((b.value-a.value)/(2*h)-w.gradient[1, 2]) < 1.e-4
    np.testing.assert_allclose(w.gradient.sum(axis=0), 0., atol=2.e-8)
    ranks = []
    for dx in (-.001, .001):
        point = at(dx)
        probe = mp2_pno_weight(point, **opts)
        actual = evaluate(point, ref, refresh=True).selection
        n = actual._decode()['choices']['pno_mp2/0,0']
        assert n == low + int(max(probe.margins) > 0.)
        ranks.append(n)
    assert sorted(ranks) == [low, low+1]


@pytest.mark.parametrize('stage', ['cc', 'mp2'])
def test_two_width_energy_and_gradient(stage):
    from electrolites.dlpno.pno_window import interpolate_cc_pno, interpolate_mp2_pno

    if stage == 'cc':
        at, mix, kwargs = hydrogen, interpolate_cc_pno, {}
    else:
        at, mix, kwargs = mp2_edge, interpolate_mp2_pno, dict(cc_ranks=(1, 2))
    center = at(0.)
    ref = evaluate(center).selection
    opts = dict(reference=ref, pair=(0, 0), low=1, width=.001, **kwargs)
    anchor = mix(center, gradient=True, **opts)
    gap = anchor.high_energy - anchor.low_energy
    assert abs(gap) > 1.e-5
    assert anchor.gap_weight is None
    corrected = dict(opts, gap=gap, gap_width=.02)
    same = mix(center, **opts, gap=gap, gap_width=opts['width'])
    assert same.energy == pytest.approx(anchor.energy, abs=1.e-11)
    for t in (0., .005):
        point = mix(at(t), gradient=True, **corrected)
        assert 0. < point.gap_weight.value < 1.
        if t:
            # The narrow switch has saturated. No second CC solve is
            # needed, but the broad gap term still has a derivative.
            assert point.weight.value == 0. and point.high_energy is None
            assert abs(point.energy-point.low_energy) > 1.e-6
        else:
            assert abs(point.gradient[1, 2]) < abs(anchor.gradient[1, 2])*.2
        h = 1.e-6
        a, b = (mix(at(t+x), **corrected) for x in (-h, h))
        assert abs((b.energy-a.energy)/(2*h)-point.gradient[1, 2]) < 3.e-6
    for t, expected in ((-.06, 1.), (.06, 0.)):
        plain = mix(at(t), gradient=True, **opts)
        z = mix(at(t), gradient=True, **corrected)
        assert z.weight.value == z.gap_weight.value == expected
        assert abs(z.energy-plain.energy) < 1.e-10
        np.testing.assert_allclose(z.gradient, plain.gradient, atol=1.e-8, rtol=0.)
    assert not center.e and not hasattr(center, 'orb')


def test_mp2_pno_window_validation():
    from electrolites.dlpno.pno_window import interpolate_mp2_pno, mp2_pno_weight

    c = mp2_edge(0.)
    ref = evaluate(c).selection
    opts = dict(solver=c, reference=ref, pair=(0, 0), low=1, width=.01)
    for kwargs in (dict(gap=.1), dict(gap_width=.005), dict(gap_width=1.),
                   dict(gap_width=.1, gap=np.nan)):
        with pytest.raises(ValueError, match='gap'):
            interpolate_mp2_pno(**opts, **kwargs)
    for ranks in ((0, 1), (2, 2), (1, 3), (1,)):
        with pytest.raises(SelectionError, match='CC ranks'):
            interpolate_mp2_pno(**opts, cc_ranks=ranks)
    broken = ref._decode()
    broken['choices']['pairs/keep/0,0'] = False
    with pytest.raises(SelectionError, match='refined MP2'):
        mp2_pno_weight(c, Selection(json.dumps(broken)), (0, 0), 1, width=.01)


def test_gpu_mp2_pno_probe_and_joint_energy(gpu_driver):
    from electrolites.dlpno.pno_window import interpolate_mp2_pno

    ref = evaluate(mp2_edge(0.)).selection
    opts = dict(reference=ref, pair=(0, 0), low=1, width=.01, cc_ranks=(1, 2),
                gap=-1.e-4, gap_width=.04)
    cpu = interpolate_mp2_pno(mp2_edge(.001), **opts)
    gpu = interpolate_mp2_pno(mp2_edge(.001, gpu_driver), **opts)
    assert abs(gpu.energy-cpu.energy) < 1.e-9
    assert abs(gpu.weight.value-cpu.weight.value) < 1.e-7
    assert abs(gpu.gap_weight.value-cpu.gap_weight.value) < 1.e-7


@pytest.mark.parametrize('cc_ranks', [None, (5, 6)])
def test_mp2_pno_window_t1_off_diagonal(cc_ranks):
    from electrolites.dlpno.pno_window import interpolate_mp2_pno

    m = water('t1').mol

    def at(dx):
        x = m.atom_coords()
        x[1, 1] += dx
        return driver(m.set_geom_(x, unit='Bohr', inplace=False), triples='t1',
                      T_CUT_ENERGY_MP2=0., T_CUT_TRACE_MP2=0., T_CUT_PNO_MP2=7.63789e-6,
                      T_CUT_TRACE=0., T_CUT_ENERGY=0., T_CUT_PNO=1.e-5, MIN_PNOS=1)

    c = at(0.)
    ref = evaluate(c).selection
    opts = dict(pair=(0, 1), low=5, reference=ref, cc_ranks=cc_ranks, width=.02)
    z = interpolate_mp2_pno(c, gradient=True, **opts)
    assert abs(z.weight.value-.5) < .001
    assert abs(z.weight.gradient[1, 1]) > 1.
    assert abs(z.high_energy-z.low_energy) > 1.e-5
    h = 1.e-5
    a, b = (interpolate_mp2_pno(at(t), **opts) for t in (-h, h))
    assert abs((b.energy-a.energy)/(2*h) - z.gradient[1, 1]) < 3.e-7
    np.testing.assert_allclose(z.gradient.sum(axis=0), 0., atol=1.e-8)


def test_linearized_gap_is_invariant_and_reports_projection_error():
    from electrolites.dlpno.pno_window import LinearizedGap

    mol = water('t1').mol
    xyz = mol.atom_coords()
    v = (xyz[1]-xyz[0])/np.linalg.norm(xyz[1]-xyz[0])
    dg = np.array([-v, v, np.zeros(3)]) * .002
    model = LinearizedGap.fit(mol, -1.e-4, dg)
    assert model.residual_rms < 1.e-13
    assert LinearizedGap.fit(mol, 0., dg+.001).residual_rms == pytest.approx(.001)
    rot = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    geom = mol.set_geom_(xyz @ rot + 2., unit='Bohr', inplace=False)
    e, g = model.at(geom)
    assert e == pytest.approx(-1.e-4, abs=1.e-12)
    np.testing.assert_allclose(g, dg @ rot, atol=1.e-12)
    geom = mol.set_geom_(xyz + .5*dg, unit='Bohr', inplace=False)
    assert model.at(geom)[0] == pytest.approx(-1.e-4 + 4.e-6, abs=1.e-12)
    with pytest.raises(ValueError, match='atom order'):
        model.at(hydrogen(0.).mol)
    with pytest.raises(ValueError, match='gradient'):
        LinearizedGap.fit(mol, .01, dg[1:])


@pytest.mark.parametrize('stage', ['cc', 'mp2'])
def test_linearized_gap_includes_model_response_outside_narrow_gate(stage):
    from electrolites.dlpno.pno_window import interpolate_cc_pno, interpolate_mp2_pno

    if stage == 'cc':
        at, mix, kwargs = hydrogen, interpolate_cc_pno, {}
    else:
        at, mix, kwargs = mp2_edge, interpolate_mp2_pno, dict(cc_ranks=(1, 2))
    center = at(0.)
    ref = evaluate(center).selection
    opts = dict(reference=ref, pair=(0, 0), low=1, width=.001, **kwargs)
    anchor = mix(center, gradient=True, **opts)
    model = anchor.linearize_gap(center.mol)
    assert model.residual_rms < 1.e-9
    with pytest.raises(ValueError, match='gap_width'):
        mix(center, gap=model, **opts)
    t = .005
    right = at(t)
    opts.update(gap=model, gap_width=.02)
    z = mix(right, gradient=True, **opts)
    assert z.weight.value == 0. and z.high_energy is None
    with pytest.raises(ValueError, match='both endpoint'):
        z.linearize_gap(right.mol)
    assert abs(z.gap_weight.value*model.at(right.mol)[1][1, 2]) > 1.e-5
    h = 5.e-6
    a, b = (mix(at(t+x), **opts) for x in (-h, h))
    assert abs((b.energy-a.energy)/(2*h)-z.gradient[1, 2]) < 3.e-7
