"""RHF triples gradients and relaxed AO densities on a fixed fragment branch."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import dlpno_fragment_triples as bench
from electrolites import dlpno_field


def _assert(a, b, tol=2.e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


def _fd(parent, opts, targets, mode, analytic, *, compare=False):
    rows = list(bench.derivatives(parent, opts, targets, mode, bench.STEPS[mode][:2], compare=compare))
    estimate = (4*rows[1][1]-rows[0][1])/3
    expected = np.asarray(analytic)
    if compare:
        expected = np.concatenate((expected, expected[:2]))
    _assert(estimate[0], expected[0], 3.e-8)
    _assert(estimate[1:len(targets)], expected[1:len(targets)], 2.e-9)
    if compare:
        _assert(estimate[-2:], expected[-2:], 3.e-8)


def _projection(density, mol, mode):
    op, _, axis = bench.fields.perturbation(mol, mode)
    return [d.dipole() @ axis if axis is not None else d.contract(op) for d in density]


def test_planned_tangent_contractions():
    results = bench.contraction_check(rank=7, repeats=1)
    for row in results.values():
        assert max(row['primal'], row['tangent']) < 1.e-12


def test_native_controls_and_archived_slopes():
    from benchmarks import dlpno_fragment_triples_orca as native

    archive = Path(native.__file__).parent/'data'/'dlpno_fragment_triples_orca.json'
    data = json.loads(archive.read_text())
    assert len(data['cases']) == 4
    for case, model in data['cases'].items():
        settings = model['settings']
        assert settings['count'] == dict(full=2, trimer=7, compact=7, exclude=5)[case]
        for mode, steps in data['steps'].items():
            request = native.deck(case, 't1', mode, steps[0])
            control = native.deck(case, 't1', mode, steps[0], native_stop=True)
            assert request.replace('\n TCutIter 0.0', '') == control
            assert ('NoTriplesFragments 1, 2' in request) == (case == 'exclude')
            # Subtracting (T)-(T0) from the twelve-place total restores
            # the separately requested semicanonical calculation.
            for key in ('t1', 't1_default'):
                row = model[key][mode]
                restored = np.array(row['energy'])-np.array(row['t'])+np.array(row['t0'])
                _assert(restored, model['t0'][mode]['energy'], 3.e-12)
        if case != 'exclude':
            assert model['t1']['iteration_cut'] == 0.
            assert model['t1_default']['iteration_cut'] == .001
        assert model['t1']['t0'] == model['t1_default']['t0']
        assert abs(model['t1']['t']-model['t1_default']['t']) > 5.e-11


@pytest.mark.parametrize('case,level', [('mixed', 't0'), ('mixed', 't1'), ('cut', 't1')])
def test_rebuild_stage_energies_at_displacements(case, level, monkeypatch):
    mol, opts = bench.problem(case)
    s = bench.solve(mol, opts, level=level)
    p = s.fragment_plan
    original = deepcopy(p.triple_terms)
    signature = bench.rhf.topology(s)
    assert len(p.screen_triplets) == 7
    if case == 'mixed':
        assert 0 < len(s.trip) < 7
        assert (0, 1, 2) in p.triple_terms['t_screened']
    else:
        # The occupied Fock cutoff removes some, but not all, substitutions.
        links = signature['triple_links']
        assert 0 < sum(map(len, links)) < sum(map(len, s._triples_couplings()))
    if level == 't1':
        assert not np.array_equal(p.tno_ranks['iteration'], p.tno_ranks['fine'])
        assert s.strong_trip.any() and not s.strong_trip.all()
    keys = bench.targets(p)
    direct = s.nuc_grad_method(method='direct', level=level)
    g = direct.kernel([2])
    parts = direct.fragment_gradients
    _assert(g, parts.total, 2.e-12)
    _assert(parts.triples, direct.components['t'], 2.e-12)
    rows = bench.gradient_rows(g, parts, keys)
    _fd(s, opts, keys, 'geometry', rows[:, 0] @ bench.direction(mol)[2])
    adj = s.nuc_grad_method(method='adjoint')
    _assert(adj.kernel([2]), g, 2.e-8)
    _assert(adj.energy, s.e['tot'])
    _assert(adj.triple_kernel(atmlst=[2]), parts.triples)
    _assert(adj.energy, s.e['t'])
    selected = (0, 1, 0)
    _assert(adj.triple_kernel(selected, [2]), parts.triple((0, 0, 1)))
    term = 't_screened' if case == 'mixed' else 'iterative_correction'
    expected = sum(parts.triple_terms[term].values())
    assert np.max(abs(expected)) > 1.e-10
    _assert(adj.triple_kernel(atmlst=[2], term=term), expected)
    # Both scalar and packed prescreen tapes produce the same contribution.
    monkeypatch.setenv('DLPNO_SPLIT_T0_SCREEN', '0')
    plain = s.nuc_grad_method(method='adjoint', checkpoint_triples=False)
    _assert(plain.triple_kernel(atmlst=[2], term=term), expected)
    assert p.triple_terms == original
    assert signature == bench.rhf.topology(s)


def test_selected_coupled_increment_and_field_closure():
    m, opts = bench.problem('close')
    s = bench.solve(m, opts, level='t1')
    keys = [('total', None), ('triples', None), ('t0_kept', None), ('iterative_correction', None),
            ('iterative_correction', (1, 0, 0)), ('triples', (2, 0, 1))]
    d = [dlpno_field.kernel(s, triple=k, term=t) for t, k in keys]
    _assert([r.energy for r in d], bench.energies(s, keys))
    assert d[4].triple == (0, 0, 1) and d[4].pair is None
    assert np.linalg.norm(d[3].dm) > 1.e-7
    assert np.linalg.norm(d[4].dm) > 1.e-9
    pair = dlpno_field.kernel(s, term='pairs')
    screened = dlpno_field.kernel(s, term='t_screened')
    _assert(d[0].dm, s.mf.make_rdm1()+pair.dm+d[1].dm, 1.e-9)
    _assert(d[1].dm, d[2].dm+d[3].dm+screened.dm)
    _assert(dlpno_field.kernel(s, term='correlation').dm, pair.dm+d[1].dm, 1.e-9)
    _assert(dlpno_field.kernel(s, triple=(1, 2, 0), integral_backend='dense').dm, d[5].dm)
    for r in d:
        _assert(r.dm, r.dm.T)
        _assert(r.dipole([.4, .8, -.7]), r.dipole(), 1.e-9)
        _assert(r.contract(m.intor('int1e_ovlp')), m.nelectron if r is d[0] else 0., 1.e-9)
    for mode in ('electric', 'ao'):
        _fd(s, opts, keys, mode, _projection(d, m, mode))


def test_expanded_against_canonical_dfccsd_t():
    m, opts = bench.problem('full')
    s = bench.solve(m, opts, level='t1')
    keys = bench.targets(s.fragment_plan)[:2]
    _assert(bench.energies(s, keys), bench.canonical(s), 1.e-10)
    d = [dlpno_field.kernel(s, term=t) for t, _ in keys]
    _fd(s, opts, keys, 'electric', _projection(d, m, 'electric'), compare=True)
    adjoint = s.nuc_grad_method(method='adjoint')
    force = np.stack([adjoint.kernel(), adjoint.triple_kernel()])
    _assert(force.sum(axis=1), 0., 1.e-9)
    _fd(s, opts, keys, 'geometry', force[:, 2] @ bench.direction(m)[2], compare=True)


@pytest.mark.parametrize('case', ['off', 'screen', 'distant'])
def test_empty_or_partially_screened_spaces(case):
    m, opts = bench.problem(case)
    s = bench.solve(m, opts, level='t1')
    plan = s.fragment_plan
    direct = s.nuc_grad_method(method='direct')
    g = direct.kernel([2])
    parts = direct.fragment_gradients
    adj = s.nuc_grad_method(method='adjoint')
    _assert(adj.kernel([2]), g, 2.e-8)
    _assert(adj.triple_kernel(atmlst=[2]), parts.triples)
    if case == 'distant':
        assert abs(s.e['dipole']) > 1.e-10 and s.trip
        assert not any({0, 2} <= set(key) for row in plan.triple_terms.values() for key in row)
        _assert(parts.triple((0, 1, 2)), 0., 0.)
    else:
        assert not s.trip and not plan.tno_ranks['fine'].size
        _assert(dlpno_field.kernel(s, term='iterative_correction').dm, 0., 0.)
        _assert(adj.triple_kernel(atmlst=[2], term='t0_kept'), 0., 0.)
        if case == 'screen':
            assert len(plan.screen_triplets) == 7 and abs(s.e['t_screened']) > 1.e-6
            _assert(parts.triples, direct.components['t_screened'])
            _assert(s.e['t'], s.e['t_screened'])
        else:
            assert not plan.screen_triplets and s.e['t'] == 0.
            _assert(parts.triples, 0., 0.)
            _assert(dlpno_field.kernel(s, term='triples').dm, 0., 0.)
    rows = np.stack([g, parts.triples])
    _fd(s, opts, bench.targets(plan)[:2], 'geometry', rows[:, 0] @ bench.direction(m)[2])


def test_exclusion_changes_the_coupled_problem():
    mol, opts = bench.problem('mixed')
    s = bench.solve(mol, opts, level='t1')
    filtered = bench.solve(mol, dict(opts, no_triples_fragments=[0, 1]), level='t1', previous=s)
    assert len(filtered.fragment_plan.screen_triplets) == 5
    plan = filtered.fragment_plan
    orig = s.fragment_plan
    for name in ('t_screened', 't0_kept'):
        assert all(2 in key for key in plan.triple_terms[name])
        for key, energy in plan.triple_terms[name].items():
            _assert(energy, orig.triple_terms[name][key], 1.e-11)
    # The active triplets solve a different linear system in the reduced model.
    assert any(abs(energy-orig.triple_terms['iterative_correction'][key]) > 1.e-12
               for key, energy in plan.triple_terms['iterative_correction'].items())
    selected = (1, 0, 0)
    _assert(dlpno_field.kernel(filtered, triple=selected).dm, 0., 0.)
    _assert(filtered.nuc_grad_method(method='adjoint').triple_kernel(selected), 0., 0.)


def test_multiple_spatial_triplets_share_one_fragment_key():
    mol, opts = bench.problem('close')
    opts.update(pair_levels={}, T_CUT_PNO=1.e-5, T_CUT_TRIPLES_WEAK=0.)
    distinct = bench.solve(mol, opts, level='t1')
    merged = bench.solve(mol, dict(opts, fragments=[[0, 1, 2, 3], [4, 5]]),
                         level='t1', previous=distinct)
    _assert(distinct.e['tot'], merged.e['tot'])
    # Two LMOs on label 0 and one on label 1 give three spatial
    # triplets at key (0,0,1). Each must enter the source exactly once.
    sources = [(0, 0, 2), (0, 1, 2), (1, 1, 2)]
    entry = (1, 0, 0)
    g = distinct.nuc_grad_method(method='direct')
    g.kernel([2])
    expected = sum(g.fragment_gradients.triple(key) for key in sources)
    adj = merged.nuc_grad_method(method='adjoint')
    _assert(adj.triple_kernel(entry, [2]), expected, 1.e-9)
    dm = sum(dlpno_field.kernel(distinct, triple=key).dm for key in sources)
    _assert(dlpno_field.kernel(merged, triple=entry).dm, dm, 1.e-9)


def test_early_frozen_triples_need_a_converged_parent():
    m, opts = bench.problem('full')
    early = bench.solve(m, dict(opts, T_CUT_ITER=1.e-3), level='t1')
    converged = bench.solve(m, opts, level='t1', previous=early)
    # The energy difference is below ordinary response tolerances,
    # yet the residual still exceeds the requested amplitude tolerance.
    assert abs(early.e['t']-converged.e['t']) < 1.e-9
    assert early._fragment_t_frozen
    with pytest.raises(RuntimeError, match='T_CUT_ITER=0'):
        dlpno_field.kernel(early)
    for method in ('direct', 'adjoint'):
        with pytest.raises(RuntimeError, match='T_CUT_ITER=0'):
            early.nuc_grad_method(method=method).kernel([2])
    assert np.isfinite(dlpno_field.kernel(converged).dipole()).all()


def test_validation_stale_selection_and_restart(tmp_path):
    m, opts = bench.problem('mixed')
    s = bench.solve(m, opts, level='t1')
    p = s.fragment_plan
    with pytest.raises(NotImplementedError, match='level'):
        s.nuc_grad_method(level='t0')
    adj = s.nuc_grad_method(method='adjoint')
    adj.triple_kernel((0, 0, 1), [2])
    for triple in ((-1, 0, 0), (1, 1), (1, 0, True), (0, 1, 3)):
        with pytest.raises(ValueError):
            adj.triple_kernel(triple)
        assert adj.de is None and adj.energy is None
    with pytest.raises(ValueError, match='term'):
        adj.triple_kernel(term='weak')
    with pytest.raises(ValueError, match='checkpoint'):
        s.nuc_grad_method(method='adjoint', response_checkpoint=tmp_path/'response').triple_kernel()
    for kwargs in (dict(triple=(0, 0, 0), pair=(0, 1)), dict(term='triples', pair=(0, 1)),
                   dict(term='pairs', triple=(0, 0, 1)), dict(term='reference', triple=(1, 1, 1))):
        with pytest.raises(ValueError):
            dlpno_field.kernel(s, **kwargs)
    for stage in ('screen', 'fine', 'iteration'):
        p.tno_ranks[stage][0] += 1
        with pytest.raises(RuntimeError, match=f'{stage} TNO ranks'):
            adj.kernel([2])
        p.tno_ranks[stage][0] -= 1
    s.strong_trip[0] = not s.strong_trip[0]
    with pytest.raises(RuntimeError, match='classification'):
        dlpno_field.kernel(s)
    s.strong_trip[0] = not s.strong_trip[0]
    row = p.triple_terms['t0_kept']
    row[next(iter(row))] += 1.e-4
    with pytest.raises(RuntimeError, match='triples energies'):
        dlpno_field.kernel(s)


@pytest.mark.parametrize('case,level', [('mixed', 't1'), ('full', 't0')])
def test_device_replay_and_selected_gradient(case, level):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')
    mol, opts = bench.problem(case)
    device = bench.solve(mol, opts, level=level, driver='gpu')
    host = bench.solve(mol, opts, level=level)
    base = device.solver
    assert not hasattr(base, '_fragment_tno_ranks')
    assert base.fragment_plan.tno_ranks.keys() == host.fragment_plan.tno_ranks.keys()
    for name, ranks in host.fragment_plan.tno_ranks.items():
        np.testing.assert_array_equal(base.fragment_plan.tno_ranks[name], ranks)
    target = (0, 1, 0)
    direct = host.nuc_grad_method(method='direct')
    expected = direct.kernel([2])
    kw = dict(backend='cupy', ri_backend='gpu')
    g = device.nuc_grad_method(method='adjoint', triples_primal_backend='gpu', **kw)
    _assert(g.kernel([2]), expected, 2.e-8)
    _assert(g.triple_kernel(target, [2]), direct.fragment_gradients.triple(target), 1.e-9)
    d = dlpno_field.kernel(device, triple=target, **kw)
    _assert(d.dm, dlpno_field.kernel(host, triple=target).dm, 1.e-9)
    assert np.linalg.norm(d.dm) > 1.e-8
