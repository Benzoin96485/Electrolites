"""Cartesian response on both sides of the high-spin chloride mirror crossing."""
import json

import numpy as np
import pytest

from benchmarks import mossbauer_mirror as m


@pytest.fixture(scope='module')
def data():
    return json.loads(m.DATA.read_text())


def test_reflection_covariance(data):
    a, b = (data['branches'][str(s)] for s in m.SIGNS)
    assert len(a) == len(b) == 7
    r = np.diag([1., 1., -1.])
    perm = [0, 1, 2, 4, 3]
    u = np.array(data['direction'])
    np.testing.assert_allclose(u[perm] @ r, -u, atol=1.e-14)
    for k, left in a.items():
        h = float(k)
        right = b[str(-h if h else 0.)]
        assert left['V'][0][2] > .73 and right['V'][0][2] < -.73
        np.testing.assert_allclose(r @ left['V'] @ r, right['V'], rtol=0., atol=3.e-8)
        for name, tol in [('energy_Eh', 2.e-11), ('rho0', 1.e-9), ('dEQ_mm_s', 3.e-9)]:
            assert abs(left[name]-right[name]) < tol
        if h:
            assert (left['energy_Eh']-b[k]['energy_Eh'])*h < 0
    x, y = a['0.0'], b['0.0']
    np.testing.assert_allclose(np.array(x['d_energy_Eh'])[perm] @ r, y['d_energy_Eh'],
                               rtol=0., atol=1.e-10)
    for backend in ('cpu', 'gpu'):
        for key in ('drho0', 'd_dEQ_mm_s', 'dV'):
            a = np.array(x[backend][key])[perm]
            transformed = np.einsum('ax...,xy->ay...', a, r)
            if key == 'dV':
                transformed = r @ transformed @ r
            np.testing.assert_allclose(transformed, y[backend][key], rtol=0., atol=6.e-8)


def test_track_the_orbital_state(data):
    # A tilted beam resolves the jump. Orientational averaging hides it.
    for h in m.STEPS:
        fixed = [max(abs(m.difference(data, s, h)['spectrum'])) for s in m.SIGNS]
        np.testing.assert_allclose(fixed, [.00073202, .00087780], atol=2.e-8, rtol=0.)
        jumping = max(abs(m.difference(data, None, h)['spectrum']))
        assert .3244 < h*jumping < .3249
        assert max(abs(m.difference(data, None, h, None)['spectrum'])) < 3.e-8
    x, y = (data['branches'][str(s)]['0.0'] for s in m.SIGNS)
    assert abs(x['energy_Eh']-y['energy_Eh']) < 3.e-12
    assert .648 < max(abs(m.profile(x)-m.profile(y))) < .65
    np.testing.assert_allclose(m.profile(x, None), m.profile(y, None), rtol=0., atol=5.e-8)


@pytest.mark.parametrize('sign', m.SIGNS)
def test_same_state_slopes(data, sign):
    central = data['branches'][str(sign)]['0.0']
    for key in ('drho0', 'dV', 'd_dEQ_mm_s'):
        cpu, gpu = (np.array(central[k][key]) for k in ('cpu', 'gpu'))
        np.testing.assert_allclose(cpu, gpu, atol=1.e-8, rtol=0)
        for field in (cpu, gpu):
            np.testing.assert_allclose(field.sum(axis=0), 0., atol=1.e-8)
    for backend in ('cpu', 'gpu'):
        assert central[backend]['backend'] == backend
        assert central[backend]['residual'] < 1.e-9
        slope = m.slopes(data, sign, backend)
        if backend == 'cpu':
            assert slope['energy_Eh']*sign == pytest.approx(7.34753e-7, abs=1.e-12)
        for h in m.STEPS:
            direct = m.difference(data, sign, h)
            tolerances = dict(energy_Eh=4.e-11, rho0=2.e-9, dEQ_mm_s=5.e-9, V=5.e-8,
                              spectrum=5.e-8)
            for key, value in slope.items():
                np.testing.assert_allclose(value, direct[key], atol=tolerances[key], rtol=0.)
