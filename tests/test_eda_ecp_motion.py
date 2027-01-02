"""Scalar effective cores, ghost motion and multiple density crossings."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import gto

from benchmarks.eda_ecp_motion import group_step, groups, stages, xenon
from benchmarks.eda_motion import case, solve
from electrolites import displacement_motion as motion
from electrolites import eda_boundary_motion as boundary


@pytest.mark.parametrize('core', ['orca7', 'def2'])
def test_xenon(core):
    errors = xenon(core)
    assert max(errors.values()) < 2.e-7, errors


@pytest.mark.parametrize('cp', [False, True])
@pytest.mark.parametrize('label,xc,channel', [
    ('nah', None, 'spin'), ('na2', None, 'alpha'), ('nah', 'pbe', 'total'),
    ('ag', None, 'total'), ('au', None, 'total'),
])
def test_stages(label, xc, channel, cp):
    errors, q = stages(label, cp, channel=channel, xc=xc, step=.002)
    assert max(errors.values()) < 2.e-7, errors
    assert errors['sum'] < 2.e-12
    assert errors['electrons'] < 2.e-11
    if label == 'au':
        assert len(q[0]) == 2
        assert np.min(np.abs(q[-1])) > .01


@pytest.mark.parametrize('cp', [False, True])
@pytest.mark.parametrize('label', ['au', 'ag', 'nah'])
def test_crossings_and_groups(label, cp):
    errors, r = groups(label, cp, limit=3, step=group_step(label))
    assert max(errors.values()) < 2.e-7, errors
    assert errors['sum'] < 2.e-12
    if label == 'au':
        assert len(r.distances) == 2
        assert r.slope[0]*r.slope[1] < 0.
        assert any(len(g.indices) > 1 for g in r.groups)


def test_grid_and_effective_charges():
    m, parts, kw = case('nah')
    mf, data = solve(m, parts, True, kw, xc='pbe')
    refs = [mf]+[s['mf'] for s in data['fragments']]
    original = [(s.grids, s.grids.mol, s.mol._atm.copy(), s.mol._ecpbas.copy(),
                 type(s.nuc_grad_method())) for s in refs]
    assert_array_equal(m.atom_charges(), [1, 1])
    assert_array_equal(refs[-1].mol.atom_charges(), [0, 1])
    assert len(refs[-1].mol._ecpbas) == 0
    v = np.ones((2, 3))
    r = boundary.kernel(mf, data, (0, 1), v)
    assert_allclose(r.distance_derivative, 0., atol=5.e-9)
    assert_allclose(r.deformation.derivative.charge, 0., atol=5.e-9)
    for s, (grid, mol, atoms, table, driver) in zip(refs, original, strict=True):
        assert grid is s.grids and mol is s.grids.mol
        assert_array_equal(s.mol._atm, atoms)
        assert_array_equal(s.mol._ecpbas, table)
        assert type(s.nuc_grad_method()) is driver


def test_reject_spin_orbit():
    m, parts, kw = case('nah')
    mf, _ = solve(m, parts, False, kw)
    m._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='scalar potential'):
        motion.kernel(mf, [.25], bond=(0, 1))
