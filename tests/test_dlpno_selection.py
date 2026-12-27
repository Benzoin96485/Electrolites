"""End-to-end selection replay and guards, using fresh SCFs at every geometry."""
import json

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import Selection, SelectionError, _Decisions, _align, evaluate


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


def test_local_gpu_rank_replay():
    cp = pytest.importorskip('cupy')
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip('CUDA device required')
    from electrolites.dlpno.local_gpu import LocalGPUDLPNO

    center = evaluate(hydrogen(0.))
    expected = evaluate(hydrogen(1.e-4), center.selection)
    actual = evaluate(hydrogen(1.e-4, LocalGPUDLPNO), center.selection)
    assert actual.energy == pytest.approx(expected.energy, abs=1.e-9)
    assert 'pno_cc/0,0' in actual.changes
    lower = evaluate(hydrogen(.0005)).selection
    probe = evaluate(hydrogen(0., LocalGPUDLPNO), lower)
    enlarged = lower.common_ranks(probe)
    assert enlarged != lower
    assert evaluate(hydrogen(0.), enlarged).energy == pytest.approx(center.energy, abs=1.e-9)
    with pytest.raises(NotImplementedError, match='CPU'):
        evaluate(water('t1', LocalGPUDLPNO), t0_width=.1)
    ref = evaluate(water('t1'))
    gpu = evaluate(water('t1', LocalGPUDLPNO), ref.selection)
    assert gpu.energy == pytest.approx(ref.energy, abs=1.e-9)
    back = evaluate(water('t1'), gpu.selection, gradient=True)
    assert back.energy == pytest.approx(gpu.energy, abs=1.e-9)
    device = evaluate(water('t1', LocalGPUDLPNO), ref.selection, gradient=True,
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
