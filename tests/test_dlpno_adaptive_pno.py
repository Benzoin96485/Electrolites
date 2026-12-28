"""Center-only adaptive CC PNO planning and fixed-branch derivatives."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno.adaptive_pno import (
    _cover, _Expand, _projector_speed, _supplement, plan_cc_pnos,
)
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.selection import Selection, SelectionError, evaluate


def water(dz=0.):
    atoms = [('O', (0, 0, 0)), ('H', (0, 1.4, 1.1+dz)), ('H', (.1, -1.43, 1.08))]
    mol = gto.M(atom=atoms, unit='Bohr', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged
    return LocalDLPNO(mf, triples='t1', frozen_core=True, localizer='boys',
                      MIN_PNOS=2, T_CUT_PNO=1.e-4, T_CUT_TRACE=0., T_CUT_ENERGY=0.,
                      E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150,
                      lmo_cut=1.e-6, pao_cut=1.e-6, T_CUT_ITER=0., verbose=0)


def test_coverage_ties_and_pair_guards():
    weights = np.array([.3, .4, .3, 0.])
    assert _cover(weights, .35) == (1,)
    assert _cover(weights, .65) == (0, 1, 2)
    assert _cover(weights, 1.) == (0, 1, 2, 3)
    choices = {'pno_cc/0,0': 2, 'pno_cc/0,1': 1, 'pno_cc/1,1': 1, 'pno_mp2/0,0': 2}
    dec = _Expand(choices, [0])
    occ = np.array([.4, .2, .1])
    assert dec.rank('pno_cc', (0, 0), 1, occ) == 2
    assert dec.rank('pno_cc', (0, 1), 2, occ) == 2
    assert dec.rank('pno_cc', (1, 1), 3, occ) == 1
    assert dec.rank('pno_mp2', (0, 0), 3, occ) == 2
    assert dec.expansions == [((0, 1), 1, 2)]
    assert choices['pno_cc/0,1'] == 1
    with pytest.raises(SelectionError, match='degenerate'):
        _Expand(choices, [1]).rank('pno_cc', (0, 1), 2, np.array([.4, .2, .2]))


def test_single_occupied_has_no_rotation():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.4', basis='6-31g', unit='Bohr', verbose=0)
    d = LocalDLPNO(scf.RHF(mol).density_fit().run(), triples=None, localizer='boys')
    ref = evaluate(d).selection
    z = plan_cc_pnos(d, ref, curvature_cutoff=2.)
    assert z.selection is ref and z.weights == (0.,) and not z.orbitals


def test_plan_replay_and_gradient(tmp_path):
    d = water()
    ref = evaluate(d).selection
    baseline = ref._decode()['choices']
    options = dict(curvature_cutoff=2., coverage=.45, pno_cutoff=0.)
    plan = plan_cc_pnos(d, ref, **options)
    joint = plan_cc_pnos(d, ref, response_step=.001, **options)
    assert joint.response_speeds and set(joint.increases) >= set(plan.increases)
    with pytest.raises(ValueError, match='rotation step'):
        plan_cc_pnos(d, ref, response_step=0.)
    assert 0 < len(plan.orbitals) < len(plan.weights)
    assert sum(plan.weights) == pytest.approx(1.)
    assert plan.extra_rank > 0
    assert not d.e and not hasattr(d, 'orb') and d.opt['T_CUT_PNO'] == 1.e-4
    assert ref._decode()['choices'] == baseline
    new = plan.selection._decode()['choices']
    changed = {k for k in new if new[k] != baseline[k]}
    assert changed == {'pno_cc/%d,%d' % pair for pair, _, _ in plan.increases}
    for pair, old, rank in plan.increases:
        assert set(pair).intersection(plan.orbitals)
        assert old < rank == baseline['pno_mp2/%d,%d' % pair]
    path = tmp_path / 'branch.json'
    plan.selection.save(path)
    branch = Selection.load(path)
    assert not plan_cc_pnos(d, branch, **options).increases
    result = evaluate(d, branch, gradient=True)
    assert result.selection._decode()['choices'] == new
    h = 1.e-4
    minus, plus = [evaluate(water(dx), branch).energy for dx in (-h, h)]
    assert result.gradient[1, 2] == pytest.approx((plus-minus)/(2*h), abs=1e-7)


def test_no_trigger_and_invalid_settings():
    d = water()
    ref = evaluate(d).selection
    inactive = plan_cc_pnos(d, ref, curvature_cutoff=0.)
    assert inactive.selection is ref and not inactive.orbitals and not inactive.increases
    with pytest.raises(SelectionError, match='reference geometry'):
        plan_cc_pnos(water(.0001), ref)
    with pytest.raises(ValueError, match='center selection'):
        plan_cc_pnos(d, None)
    for kw in [dict(coverage=0.), dict(coverage=1.1), dict(curvature_cutoff=np.nan),
               dict(trace=-1.), dict(energy=np.inf), dict(pno_cutoff=-1.)]:
        with pytest.raises(ValueError, match='thresholds'):
            plan_cc_pnos(d, ref, **kw)


def test_projector_response_is_independent_of_internal_axes():
    h = .001
    metric = np.diag([1., 4., 9.])

    def frame(t):
        return np.array([[np.cos(t), 0.], [0., .5], [np.sin(t)/3., 0.]])

    swap = np.array([[0., -1.], [1., 0.]])
    a, b = frame(-h), frame(h)
    assert _projector_speed(a, a @ swap, metric, h) == pytest.approx(0., abs=1.e-11)
    assert _projector_speed(a, b @ swap, metric, h) == pytest.approx(np.sin(2*h)/(2*h))


def test_response_supplements_incident_pairs_and_preserves_ties():
    speeds = (((2, 5), 7.), ((5, 5), 7.-1e-7), ((0, 1), 2.), ((0, 4), .1))
    assert _supplement(speeds, (2, 5)) == ()
    assert _supplement(speeds, (0,)) == ((2, 5), (5, 5))
    assert _supplement(speeds, (), fraction=.45) == ((2, 5), (5, 5))
    assert _supplement((), (0,)) == ()
