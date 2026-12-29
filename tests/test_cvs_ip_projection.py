"""Independent controls for RHF CVS-IP and the order-dependent ORCA output."""

import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import cvs_ip_projection as ip
from benchmarks import cvs_ip_projection_orca as control


@pytest.fixture(scope='module')
def data():
    cases = json.loads(control.DATA.read_text())['cases']
    assert set(cases) == {control.key(*job) for job in control.jobs()}
    return cases


@pytest.fixture(scope='module')
def water():
    return ip.reference('water_dz')


@pytest.mark.parametrize('name', ['heh', 'lih', 'h6', 'beh2'])
def test_small_systems(name, data):
    p = ip.reference(name)
    ip.compare(p, 0, 'full', data[control.key(name, 'full', 0)])
    _, strict, ordered = ip.compare(p, 0, 'cvs', data[control.key(name, 'cvs', 0)])
    if name == 'beh2':
        assert ordered - strict > 3e-6
    else:
        assert abs(ordered - strict) < 1e-11
    if name == 'lih':
        assert abs(ip.pole(ip.space(p, 0, 'all_singles')) - strict) > 2e-6


def test_two_hole_ordering(water, data):
    """An extra one-hole row appears only after doubles enter the trial vector."""
    obs = data['water_dz_cvs_0']
    y, strict, ordered = ip.compare(water, 0, 'cvs', obs)
    assert abs(ordered - strict) > 3.6e-5
    strict_it = ip.history(ip.space(water, 0, 'strict'))
    assert_allclose(strict_it[0], y[0], rtol=0, atol=1e-12)
    assert abs(strict_it[1, 0]-y[1, 0]) < 1e-12
    assert abs(strict_it[1, 1]-obs['residual'][1]) > 1e-4
    assert abs(strict_it[2, 0]-obs['omega'][2]) > 1e-4
    assert abs(y[2, 0]-obs['omega'][2]) < 5e-9
    for rule in ('first', 'second', 'all_singles'):
        partial = ip.history(ip.space(water, 0, rule))
        assert abs(partial[1, 1]-obs['residual'][1]) > 3e-5


def test_valence_change_of_basis(water):
    """Relabeling occupied columns must preserve the strict projected pole."""
    vals = ip.change_basis(water, [1, 4])
    assert_allclose(vals[:, 0], vals[0, 0], atol=1e-11, rtol=0)
    assert vals[0, 1] - vals[1, 1] > 3.5e-5
    assert vals[0, 1] - vals[2, 1] > 1.7e-5


def test_bend_swaps_occupied_order(data):
    shifts = []
    for name, sign in [('bend20', 1), ('bend22', -1)]:
        p = ip.reference(name)
        assert_allclose(p.parity, [sign, -sign])
        obs = data[control.key(name, 'cvs', 0)]
        y, strict, ordered = ip.compare(p, 0, 'cvs', obs)
        swapped = ip.change_basis(p, [2, 3])[1, 1]
        shifts.append(np.array([obs['omega'][-1], y[-1, 0], ordered, swapped]) - strict)
    actual, replayed, direct, swapped = shifts[1]-shifts[0]
    assert actual < -2.3e-7 and swapped > 2.3e-7
    assert_allclose([replayed, direct], actual, atol=4e-9, rtol=0)


def test_other_core_and_held_out_molecule(data):
    p = ip.reference('h2co')
    for c in (0, 1):
        obs = data[control.key('h2co', 'cvs', c)]
        ip.compare(p, c, 'cvs', obs)
    # The two rules almost coincide for the final eigenvalue, but the
    # intermediate residuals on the second core distinguish them.
    other = ip.history(ip.space(p, 1, 'spectator'))
    assert max(abs(other[:, 1]-obs['residual'])) > 4e-5


def test_davidson_threshold_and_displacements(water, data):
    default = data['water_dz_default_0']
    tight = data['water_dz_tight_0']
    assert default['threshold'] == tight['threshold'] == 1e-8
    assert_allclose(default['omega'], tight['omega'], atol=5e-11, rtol=0)
    y = ip.history(ip.space(water, 0, 'ordered'), precondition=True)
    assert len(y) == len(default['omega']) == 18
    assert abs(y[-1, 0]-default['omega'][-1]) < 3e-9
    assert max(abs(y[:, 0]-default['omega'])) > 1e-5
    errors = ip.water_errors()
    assert errors[0, 0] > 3.6e-5 and errors[0, 1] < 2.3e-7
    assert errors[3, 0] > 3.7e-6 and errors[3, 1] < 6e-7
