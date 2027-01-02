"""Separate one-electron HF occupation counting from bare-core response."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.hf1e_rij import check, delta, modes, reference, solve
from electrolites import atomic_response


@pytest.mark.parametrize('label,only', [
    ('uhf1', True), ('core', True), ('uhf1', False), ('uhf1', None)])
def test_reduced_functional(label, only):
    row = check(label=label, only=only)
    assert max(row['errors'].values()) < 1.e-9
    if label == 'uhf1' and only:
        assert row['field_alpha'] < 5.e-8
        assert row['field_beta'] < 2.e-6
        assert_allclose(row['alpha_yy'], 5.0332404391, rtol=0., atol=1.e-8)
    else:
        assert_allclose(row['alpha_yy'], 5.0334228145, rtol=0., atol=1.e-8)


@pytest.mark.parametrize('freq', [0., .1, .12j])
def test_atomic_partition(freq):
    mf = solve('uhf1', None, None)
    expected = reference(modes(mf, delta(mf, 0.)), freq)
    atom = atomic_response.analyze(mf, level=3, freq=freq)
    assert_allclose(atom['analytic'], expected['dipole_dipole'], rtol=0., atol=1.e-9)
    assert_allclose(atom['polarizability'].sum(axis=0), expected['dipole_dipole'],
                    rtol=0., atol=1.e-6)
    ij = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
    assert_allclose(atom['analytic_quadrupole_response'][ij],
                    expected['quadrupole_dipole'], rtol=0., atol=1.e-9)
    assert abs(np.sum(atom['charge_response'], axis=0)).max() < 1.e-6
