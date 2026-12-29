"""Independent CPU controls and pre-device CVS-EE checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import scf

pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc_xas import (  # noqa: E402
    CH2, NH2, determinants, errors, full_projection, packed_rows, reference,
)


@pytest.fixture(scope='module')
def nh2():
    return reference()


@pytest.fixture(scope='module')
def solver():
    pytest.importorskip('cupy')
    from electrolites.uadc_xas import CVSEE
    return CVSEE


@pytest.mark.parametrize('atom,spin,cores,double',
                         [(NH2, 1, ([0], [0]), False), (CH2, 2, ([0], [0]), True)])
def test_full_ground_cpu_projection(atom, spin, cores, double):
    mf = reference(atom, spin)
    exact = determinants(mf, cores, correlate_core=True, include_double_core=double)
    full = full_projection(mf, cores, include_double_core=double)
    delta = errors(exact, full)
    assert max(delta.values()) < 1.e-9, delta


def test_default_independent_adcc_sticks(nh2):
    # adcc 0.17.0 cvs_adc2 with a UHF reference, see --adcc in the benchmark.
    result = determinants(nh2, ([0], [0]))
    assert result.matrix.shape == (60, 60)
    assert_allclose(result.energy, [14.62676028, 15.22027682, 15.27534953, 15.29746865],
                    atol=2.e-7, rtol=0.)
    assert_allclose(result.f, [.0517779452, .000080793365, .0383306476, .00456282446],
                    atol=2.e-7, rtol=0.)
    for dm in (result.transition, result.difference):
        assert_allclose(np.einsum('snpq,pq->sn', dm, nh2.get_ovlp()), 0., atol=1.e-10)


@pytest.mark.parametrize('double', [False, True])
def test_rows_and_frozen_indices(nh2, solver, double):
    core = ([3, 1], [2])
    frozen = ([0, 2, 6], [1, 5])
    a = solver(nh2, core_orbitals=core, frozen=frozen, include_double_core=double)
    rows = packed_rows(nh2, core, frozen, double)
    assert_array_equal(a.configuration_indices, rows)
    assert a.core_orbitals == ((1, 3), (2,)) and a.ncvs is None
    core[0].clear()
    a.configuration_indices[:] = 0
    assert_array_equal(a.configuration_indices, rows)
    assert a.core_orbitals == ((1, 3), (2,))
    a = solver(nh2, ncvs=1, include_double_core=double)
    assert tuple(map(len, a._projection())) == (2, 3, 4, 48 if double else 42, 9)
    assert_array_equal(a.configuration_indices,
                       packed_rows(nh2, ([0], [0]), include_double_core=double))
    with pytest.raises(AttributeError):
        a.include_double_core = True
    with pytest.raises(AttributeError):
        a.correlate_core = True


def test_validation(nh2, solver):
    for kwargs in ({}, {'ncvs': 0}, {'ncvs': 5}, {'core_orbitals': ([1], [])},
                   {'ncvs': 1, 'core_orbitals': ([0], [0])}, {'ncvs': 1, 'frozen': 1},
                   {'core_orbitals': ([1], [0]), 'frozen': ([1], [2])},
                   {'ncvs': 1, 'correlate_core': 1}, {'ncvs': 1, 'include_double_core': None}):
        with pytest.raises(ValueError):
            solver(nh2, **kwargs)
    with pytest.raises(TypeError, match='UHF'):
        solver(scf.ROHF(nh2.mol), ncvs=1)
    with pytest.raises(NotImplementedError):
        solver(nh2, ncvs=1, method='adc(2)-x')
    a = solver(nh2, ncvs=1)
    assert not a.correlate_core and not a.include_double_core
    for count in (False, 0, 1.5, 61):
        with pytest.raises(ValueError, match='60'):
            a.kernel(nroots=count)
    for routine in (a.single_weights, a.transition_dipole, a.oscillator_strengths):
        with pytest.raises(RuntimeError, match='kernel'):
            routine()
    for kind in ('ip', 'ea'):
        a.method_type = kind
        with pytest.raises(NotImplementedError, match='neutral'):
            a.kernel()
