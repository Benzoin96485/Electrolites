"""CPU controls and pre-device validation for molecular CVS-IP-UADC(2)."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from pyscf import scf

pytest.importorskip('pyscf.adc.uadc_ip_cvs')
from benchmarks.uadc import CH2, NH2, reference  # noqa: E402
from benchmarks.uadc_cvs import CO, controls, spin_orbital  # noqa: E402


@pytest.fixture(scope='module')
def nh2():
    return reference()


@pytest.fixture(scope='module')
def solver():
    pytest.importorskip('cupy')
    from electrolites.uadc_cvs import CVSIP
    return CVSIP


@pytest.mark.parametrize('atom,spin,prefix', [(NH2, 1, 1), (CH2, 2, 1), (CO, 0, 2)])
def test_independent_full_ip_and_native_cvs(atom, spin, prefix):
    data, errors = controls(reference(atom, spin), prefix)
    assert 0 < len(data.rows) < data.dimension
    assert max(errors.values()) < 1.e-9, errors


def test_projection_indices(nh2, solver):
    a = solver(nh2, ncvs=np.int64(1))
    assert a.core_orbitals == ((0,), (0,)) and a.ncvs == 1
    assert a.method_type == 'ip' and a.compute_properties
    assert tuple(map(len, a._ip_projection())) == (1, 1, 8, 24, 16, 9)
    assert_array_equal(a.configuration_indices, spin_orbital(nh2, a.core_orbitals).rows)
    # Both mixed-spin blocks include the opposite-spin core-core pair.
    assert {0, 5, 29, 89}.issubset(a.configuration_indices)
    assert_array_equal(a.configuration_indices,
                       solver(nh2, core_orbitals=([0], [0])).configuration_indices)
    with pytest.raises(AttributeError):
        a.ncvs = 2
    with pytest.raises(AttributeError):
        a.core_orbitals = ([1], [1])


def test_original_indices_survive_freezing(nh2, solver):
    selected = ([3, 1], [2])
    frozen = ([0, 2, 6], [1, 5])
    a = solver(nh2, core_orbitals=selected, frozen=frozen)
    assert a.ncvs is None and a.core_orbitals == ((1, 3), (2,))
    data = spin_orbital(nh2, selected, frozen)
    selected[0].clear()
    frozen[0].clear()
    a.configuration_indices[:] = 0
    assert a.core_orbitals == ((1, 3), (2,))
    assert_array_equal(a.configuration_indices, data.rows)
    # With all active holes selected, the 2h1p list is the complete IP list.
    all_active = solver(nh2, frozen=1, core_orbitals=([1, 2, 3, 4], [1, 2, 3]))
    assert_array_equal(all_active.configuration_indices, np.arange(88))


def test_reject_invalid_core_or_method(nh2, solver):
    for count in (None, True, np.bool_(True), -1, 0, 1., 5, [1, 1]):
        with pytest.raises(ValueError):
            solver(nh2, ncvs=count)
    for core in (1, np.array(1), [], ([0],), (0, 0), ([], [1]), ([0], [0, 0]),
                 ([1, 1], [2]), ([False], [0]), ([0.], [0]), ([0], [-1]),
                 ([5], [0]), ([0], [4]), ([[0]], [0]), ([0], np.array(0))):
        with pytest.raises(ValueError):
            solver(nh2, core_orbitals=core)
    with pytest.raises(ValueError, match='exactly one'):
        solver(nh2, ncvs=1, core_orbitals=([0], [0]))
    for frozen in (1, (None, 1), ([0], [3]), ([2], [1])):
        with pytest.raises(ValueError, match='frozen'):
            solver(nh2, ncvs=2, frozen=frozen)
    with pytest.raises(TypeError, match='UHF'):
        solver(scf.ROHF(nh2.mol), ncvs=1)
    mf = copy(nh2)
    mf.converged = False
    with pytest.raises(RuntimeError, match='converge'):
        solver(mf, ncvs=1)
    for method in ('adc(2)-x', 'adc(3)'):
        with pytest.raises(NotImplementedError):
            solver(nh2, ncvs=1, method=method)
    for key, value in (('method_type', 'ea'), ('method_type', 'ee'),
                       ('method', 'adc(3)'), ('with_df', object())):
        a = solver(nh2, ncvs=1)
        setattr(a, key, value)
        with pytest.raises(NotImplementedError):
            a.kernel()


def test_projected_root_bound_and_state(nh2, solver):
    a = solver(nh2, ncvs=1)
    for count in (False, 0, 1.5, 60):
        with pytest.raises(ValueError, match='59'):
            a.kernel(nroots=count)
    with pytest.raises(RuntimeError, match='kernel'):
        a.one_hole_weights()
    with pytest.raises(RuntimeError, match='kernel'):
        a.spectrum([1.], .3)
