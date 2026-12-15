"""Fragment rule validation and pair bookkeeping without CUDA."""
from types import SimpleNamespace

import numpy as np
import pytest

from electrolites.dlpno.fragments import make_plan
from electrolites.dlpno.options import make_options


def plan(atoms, levels=None, skip=None, **overrides):
    return make_plan(3, make_options('loose', **overrides), overrides, atoms, levels, skip)


@pytest.mark.parametrize('atoms', [[], [[0], []], [[0, 1]], [[0, 1], [1, 2]], [[0, 1, 3]],
                                   [[0, 1, -1]], [[False, 1, 2]], [[0, 1., 2]]])
def test_invalid_partition(atoms):
    with pytest.raises(ValueError):
        plan(atoms)


@pytest.mark.parametrize('levels', [{(0, 2): 'loose'}, {(0, 0): 'invalid'}, {(0,): 'normal'},
                                    {(1, 0): 'loose', (0, 1): 'tight'}, {(0, -1): 'tight'}])
def test_invalid_rules(levels):
    with pytest.raises(ValueError):
        plan([[0], [1, 2]], levels)


def test_no_partition():
    assert plan(None) is None
    with pytest.raises(ValueError, match='require fragments'):
        plan(None, {(0, 1): 'tight'})
    with pytest.raises(ValueError, match='fragment index'):
        plan([[0, 1], [2]], skip=[2])


def test_population_assignment_and_signed_pair_terms():
    p = plan([[0, 2], [1]], {(1, 0): 'TightPNO'}, [1], T_CUT_DO=.012)
    assert p.levels.tolist() == [['loose', 'tight'], ['tight', 'loose']]
    assert all(c['T_CUT_DO'] == .012 for c in p.active)
    assert p.options['tight']['T_CUT_PRE'] < p.options['loose']['T_CUT_PRE']
    # Unequal overlap population on the two atoms, with one negative contribution.
    s = np.array([[1., .4, 0.], [.4, 1., 0.], [0., 0., 1.]])
    c = np.array([[1., 0.], [-.1, 1.], [0., 0.]])
    obj = SimpleNamespace(orb=SimpleNamespace(C_lmo=c, S=s), bf_atom=np.arange(3),
                          n=2, doi_ij=np.zeros((2, 2)), dip_b=np.zeros((2, 2)),
                          dip_e=np.array([[0., -.3], [-.2, 0.]]), opt=make_options())
    p.bind(obj)
    np.testing.assert_allclose(p.populations, [[.96, 0.], [-.03, 1.]])
    np.testing.assert_array_equal(p.lmo_fragments, [0, 1])
    np.testing.assert_array_equal(p.exclude_triples, [False, True])
    np.testing.assert_allclose(p.pair_terms['dipole'], [[0., -.5], [0., 0.]])
    obj.dip_b[0, 1] = obj.dip_b[1, 0] = 5e-7
    p.bind(obj)
    assert p.mask.all()
    assert not p.pair_terms['dipole'].any()
    p.record_triples('t0_kept', [(1, 0, 1), (0, 1, 1)], [-.4, -.2])
    assert p.triple_terms['t0_kept'][(0, 1, 1)] == pytest.approx(-.6)
    with pytest.raises(RuntimeError, match='reconstruct'):
        p.result(-10., {'corr': 0.})


@pytest.mark.parametrize('level', [None, '', {'pno': 'hf', 'T_CUT_PRE': 1.},
                                   {'T_CUT_DO': float('nan')}, {'MIN_TNOS': 3}])
def test_invalid_custom_levels(level):
    with pytest.raises(ValueError):
        plan([[0], [1, 2]], {(0, 1): level})


def test_custom_pair_precedence():
    rule = {'pno': 'very_tight', 'T_CUT_DO': .008, 'T_CUT_MKN': .0002}
    p = plan([[0], [1, 2]], {(1, 0): rule}, T_CUT_DO=.02)
    mixed = p.options[p.levels[0, 1]]
    assert mixed['PNO'] == 'very_tight'
    assert mixed['T_CUT_DO'] == .008 and mixed['T_CUT_MKN_PRE'] == .02
    assert p.options[p.levels[0, 0]]['T_CUT_DO'] == .02
    assert rule['pno'] == 'very_tight'
