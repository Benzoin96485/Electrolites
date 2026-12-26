"""HFLD fragment and subsystem rules without CUDA."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto

from electrolites.dlpno.fragments import auto_fragments, make_plan
from electrolites.dlpno.options import make_options


def test_components_and_bond_overrides():
    m = gto.M(atom='H 0 0 0; He 0 0 4; H 0 0 .74; He 0 0 7', verbose=0)
    assert auto_fragments(m) == [[0, 2], [1], [3]]
    assert auto_fragments(m, disconnect=[(2, 0)]) == [[0], [1], [2], [3]]
    assert auto_fragments(m, connect=[(3, 1), (2, 3)]) == [[0, 1, 2, 3]]
    with pytest.raises(ValueError, match='conflicting'):
        auto_fragments(m, connect=[(1, 0)], disconnect=[(0, 1)])
    with pytest.raises(ValueError, match='different'):
        auto_fragments(m, connect=[(1, 1)])
    with pytest.raises(ValueError, match='atom index'):
        auto_fragments(m, disconnect=[(0, 4)])
    for scale in (0, -1, False, np.nan, np.inf):
        with pytest.raises(ValueError, match='scale'):
            auto_fragments(m, scale)


def test_water_and_translation():
    m = gto.M(atom='O 0 0 0; H 0 0 .96; H .93 0 -.24; O 0 0 2.9; '
                   'H .8 .4 3.3; H -.8 .4 3.3', verbose=0)
    assert auto_fragments(m) == [[0, 1, 2], [3, 4, 5]]
    m.set_geom_(m.atom_coords()+np.array([2., -7., 10.]), unit='Bohr')
    assert auto_fragments(m) == [[0, 1, 2], [3, 4, 5]]


def plan():
    return make_plan(3, make_options(), {}, [[0], [1], [2]], None, None)


@pytest.mark.parametrize('groups', [[], [[0, 1, 2]], [[1], [2]], [[0], [1, 2], []],
                                    [[0], [1, 2, 0]], [[0, 3], [1, 2]], [[0, True], [2]]])
def test_subsystem_is_a_partition(groups):
    with pytest.raises(ValueError):
        plan().restrict_doubles(groups)


def test_inactive_pairs_never_contribute_to_distant_or_weak_energy():
    p = plan()
    p.restrict_doubles([[2, 0], [1]])
    s = SimpleNamespace(orb=SimpleNamespace(C_lmo=np.eye(3), S=np.eye(3)),
                        bf_atom=np.arange(3), n=3, doi_ij=np.zeros((3, 3)),
                        dip_b=np.zeros((3, 3)), dip_e=-np.ones((3, 3)))
    p.bind(s)
    np.testing.assert_array_equal(p.pair_terms['dipole'], [[0, -1, 0], [0, 0, -1], [0, 0, 0]])
    p.i, p.j = np.array([0, 1, 0, 2]), np.array([1, 0, 2, 0])
    p.pair_terms['sc_lmp2'] = np.zeros((3, 3))
    p.pair_options = [make_options()]*4
    s.doubles_mask = np.array([True, True, False, False])
    s.de_pno = np.array([-1., -1., -9., -9.])*1e-8
    s.opt = make_options()
    energies = np.array([-1e-5, -1e-5, -.1, -.1])
    p.classify(s, energies)
    assert p.weak_only
    assert s.e_lmp2 == pytest.approx(-2e-5, abs=1e-14)
    assert s.de_pno_total == pytest.approx(-2e-8, abs=1e-14)
    assert p.weak_dispersion[0, 1] == pytest.approx(-1.00002002, abs=1e-14)
    assert p.weak_dispersion[0, 2] == 0.
