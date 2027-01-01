"""Tunneling gaps, symmetry zeros, velocity dependence and finite-time dynamics."""
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.spatial.transform import Rotation

from benchmarks import aniso_tunneling as bench
from electrolites import aniso, aniso_giant_spin as gs, aniso_tunneling as at

X, Y, Z = np.eye(3)
MU = aniso.MUB_CM


def test_offset_reversal_and_basis():
    m = gs.from_coefficients(.5, {}, g=2.)
    offset = [.02, -.04, -.37]
    a = at.crossing(m, [.24, .5], 3*Z, offset=offset)
    b = at.crossing(m.model(), [.5, .24], Z, offset=offset)
    assert_allclose(a.field_t, .37)
    assert_allclose(a.vector_t, [.02, -.04, 0.], atol=1.e-14)
    assert_allclose(a.splitting_cm, 2*MU*np.hypot(.02, .04))
    assert_allclose(a.splitting_cm, b.splitting_cm)
    assert_allclose(a.moments_mu_b, [1., -1.])
    assert_allclose(a.slope_difference_cm_t, 2*MU)
    assert a.resolved and np.isinf(a.outer_gap_bound_cm)
    rot = Rotation.from_rotvec([1.01, -.37, .65]).as_matrix()
    c = at.crossing(m.model().rotated(rot), [-.5, -.24], -rot @ Z, offset=rot @ offset)
    assert_allclose(c.field_t, -a.field_t)
    assert_allclose(c.splitting_cm, a.splitting_cm)
    assert_allclose(c.vector_t, rot @ a.vector_t)
    assert_allclose(c.moments_mu_b, -a.moments_mu_b[::-1])


def test_broadcast_probability_and_small_limit():
    speeds = np.array([1.e-9, 1., 1.e8])
    gap = np.array([0., 1.e-18, 1.e-8, 1.])[:, None]
    p = at.landau_zener(gap, 2., speeds)
    assert_array_equal(p[0], 0.)
    assert_array_equal(p[-1], 1.)
    assert_allclose(p[1], np.pi*1.e-36/(4*at.HBAR_CM_S*speeds), rtol=1.e-13, atol=0.)
    assert np.all(np.diff(p[2]) < 0)
    assert at.landau_zener(1.e-300, 1.e-300, 1.e-300) == 1.


def test_linear_ramp_direct_and_reversed():
    # Spin one-half has full gap 2 mu_B Bx and opposing slopes +/- mu_B.
    # Set speed analytically for half transfer and evolve the *original* model.
    m = gs.from_coefficients(.5, {}, g=2.)
    bx = 1.e-7
    v = np.pi*MU*bx**2/(at.HBAR_CM_S*np.log(2.))
    r = at.crossing(m, [-.1, .1], Z, offset=bx*X)
    p = r.passage(v)
    assert_allclose(p.switch_probability, .5, rtol=1.e-13)
    assert p.distortion_bound == 0. and p.edge_widths > 1.e5
    edge = p.width_t*32
    for ends in ([-edge, edge], [edge, -edge]):
        out = at.propagate(m, ends, Z, v, offset=bx*X)
        assert_allclose(out.populations, [.5, .5], atol=4.e-5)
        assert out.unitarity_error < 2.e-8
        assert np.sign(out.initial_moment_mu_b) == np.sign(ends[0])
    exact = at.propagate(m, [-edge, edge], Z, v)
    assert_allclose(exact.populations, [0., 1.], atol=2.e-8)
    assert_allclose(exact.final_moment_mu_b, exact.initial_moment_mu_b, atol=2.e-8)


def test_multilevel_finite_ramp_against_unitary_product():
    # All three states are coupled by a tilted field. The separate
    # reference uses explicit S=1 matrices and a product of exponentials.
    d, rhombic, bx, by = -.8, .012, .032, -.026
    m = gs.from_coefficients(1., {(2, 0): d/3, (2, 2): rhombic}, g=2.)
    off = bx*X+by*Y
    r = at.crossing(m, [-.2, .2], Z, offset=off)
    assert 0 < r.mixing_cm_t and r.outer_gap_bound_cm > 0.
    assert r.passage(1.e8).distortion_bound < .001
    speed = 1.5e8
    lo, hi = -.12, .15
    result = at.propagate(m, [lo, hi], Z, speed, offset=off, rtol=1.e-11)
    v = np.sqrt(2)*MU*(bx-1j*by)

    def diagonal(b):
        h = np.array([[d+2*MU*b, v, rhombic], [v.conjugate(), 0., v],
                      [rhombic, v.conjugate(), d-2*MU*b]])
        return np.linalg.eigh(h)
    state = diagonal(lo)[1][:, 0]
    points = 4096
    dt = (hi-lo)/(points*speed)
    for b in lo+(np.arange(points)+.5)*(hi-lo)/points:
        e, u = diagonal(b)
        state = u @ (np.exp(-1j*dt*e/at.HBAR_CM_S)*(u.conj().T @ state))
    assert_allclose(result.populations, abs(diagonal(hi)[1].conj().T @ state)**2,
                    atol=2.e-7)
    assert_allclose(result.final_moment_mu_b, -2*(abs(state[0])**2-abs(state[2])**2),
                    atol=2.e-7)
    assert result.unitarity_error < 1.e-9


def test_degeneracy_at_sweep_endpoints_and_resource_limit():
    m = gs.from_coefficients(.5, {}, g=2.)
    result = at.propagate(m, [0., .1], Z, 1.e9, initial=1)
    assert result.initial_start == 0 and result.initial_size == 2
    assert_allclose(result.populations, [.5, .5])
    assert_allclose(result.final_moment_mu_b, 0., atol=1.e-12)
    reverse = at.propagate(m, [.1, 0.], Z, 1.e9)
    assert_array_equal(reverse.final_sizes, [2])
    assert_allclose(reverse.populations, [1.])
    with pytest.raises(RuntimeError, match='max_evaluations'):
        at.propagate(m, [-1., 1.], Z, .01, max_evaluations=8)


def test_unresolved_and_intruding_pair():
    m = gs.from_coefficients(.5, {}, g=2.)
    for offset in [X*0., X*1.e-16, X*1.e-9]:
        r = at.crossing(m, [-1., 1.], Z, offset=offset, atol_cm=1.e-8)
        assert not r.resolved
        with pytest.raises(ValueError, match='below resolution'):
            r.passage(.1)
        with pytest.raises(ValueError, match='below resolution'):
            r.two_state()
    n = gs.from_coefficients(1., {(2, 0): -.1}, g=2.)
    with pytest.raises(ValueError, match='not guaranteed isolated'):
        at.crossing(n, [-.2, .2], Z)
    with pytest.raises(ValueError, match='minimum'):
        at.crossing(m, [.1, .2], Z)
    with pytest.raises(ValueError, match='minimum'):
        at.crossing(gs.from_coefficients(.5, {}, g=0.), [-1., 1.], X)
    with pytest.raises(ValueError, match='width'):
        at.crossing(m, [-.01, .01], Z, offset=X*.02).passage(.01)


def test_sector_zeros_and_forbidden_symmetries():
    m = gs.from_coefficients(.5, {}, g=2.)
    op = np.array([[0., -1j], [1j, 0.]])
    zero = at.quench(m, [.7, -.7], Y, op, offset=.2*Y)
    assert_allclose(zero.field_t, -.2)
    assert_allclose(zero.slopes_cm_t, [MU, -MU])
    with pytest.raises(ValueError, match='broken'):
        at.quench(m, [-.7, .7], Y, op, offset=.01*Z)
    with pytest.raises(ValueError, match='sign change'):
        at.quench(m, [.1, .7], Y, op)
    for bad in [np.zeros((2, 2)), 1j*op, np.eye(3)]:
        with pytest.raises(ValueError, match='involution'):
            at.quench(m, [-1., 1.], Y, bad)
    # The selected pair coincides with an additional same-sector state.
    identity = np.eye(4)
    spin = np.zeros((3, 4, 4))
    zeeman = spin.copy()
    zeeman[2] = np.diag([1., 1., -1., -1.])
    many = aniso.SpinOrbitModel(np.zeros(4), spin, zeeman)
    with pytest.raises(ValueError, match='within a sector'):
        at.quench(many, [-1., 1.], Z, identity*zeeman[2])


def test_fe8_quenching_parity_and_period():
    # Independent 35-digit ladder diagonalization. See --precise.
    reference = [[.127918101835, .383754305505],
                 [.203180156164, .607456173536, 1.011962514079, 1.290684955538]]
    for i, intervals in enumerate([bench.QUADRATIC, bench.QUARTIC]):
        m = bench.fe8(bool(i))
        points = [at.quench(m, b, X, bench.REVERSAL) for b in intervals]
        for r, value in zip(points, reference[i], strict=True):
            assert abs(r.field_t-value) < r.field_resolution_t
            assert not bench.resonance(m, bx=r.field_t).resolved
        assert_allclose([p.field_t for p in points], reference[i], rtol=0.,
                        atol=4.e-6 if not i else 2.e-7)
    assert_allclose(np.diff(reference[0]), np.sqrt(2*.046*(.046+.275))*aniso.KB_CM/MU)
    assert_allclose(np.diff(reference[1])[:2], .41, atol=.006)
    assert_allclose(np.diff(reference[1])[-1], .27872244)
    zero, odd, even = [bench.resonance(bench.fe8(), j) for j in range(3)]
    assert_allclose(zero.splitting_cm/aniso.KB_CM, 4.518256157e-8, rtol=1.e-6, atol=0.)
    assert not odd.resolved and even.resolved
    assert_allclose([odd.field_t, even.field_t], [.21456384808, .42905732959])
    assert bench.resonance(bench.fe8(), 1, .2).resolved
    assert_allclose(zero.passage(.001).switch_probability, .01551548, rtol=2.e-6)
    medium = [bench.resonance(bench.fe8(), by=y).splitting_cm for y in [0., .1, .2, .3]]
    assert np.all(np.diff(medium) > 0)


def test_native_ratio_guard_and_energy_tables():
    data = json.loads(bench.DATA.read_text())
    controls = dict(bench.inputs())
    assert set(controls) == set(data)
    assert len(data) == 52 and sum(r['ok'] for r in data.values()) == 26
    assert sum(len(r.get('levels', [])) for r in data.values()) == 185
    assert sum(np.size(r.get('zeeman', [])) for r in data.values()) == 8996
    for name, row in data.items():
        assert row['input'] == controls[name]
        assert row['status'] == 0
        _, _, d, ratio = bench.params(row['input'])
        assert row['ok'] == (abs(ratio/d) <= 1/3)
        if not row['ok']:
            assert row['error'] == bench.ERROR
            continue
        zero, field, _ = bench.compare(row)
        assert zero < 1.e-12 and field < 1.8e-5
    assert data['mini-g03_half']['ok'] and not data['mini-g04_half']['ok']
    assert data['mini-g09_half']['ok'] and not data['mini-g10_half']['ok']
    assert_allclose(data['g01']['levels'], [0., .02, .21])
    assert bench.compare(data['g01'], convention='opposite')[1] > .0199
    assert bench.compare(data['g01'], convention='energy')[0] > .0799
    assert not data['fe8x']['ok'] and data['fe8x_scaled']['ok']
    row = data['fe8x_scaled']
    assert_allclose(row['levels'][1]/4, 6.83492523e-10*aniso.KB_CM, rtol=2.e-4, atol=0.)
    assert bench.compare(row)[2] < 1.5e-13


@pytest.mark.parametrize('args', [(-1., 2., 1.), (1., 0., 1.), (1., 2., -1.),
                                 (np.nan, 2., 1.), (0., 1j, 1.), (1., 1., [])])
def test_invalid_probability(args):
    with pytest.raises(ValueError):
        at.landau_zener(*args)


def test_invalid_sweep():
    m = gs.from_coefficients(.5, {}, g=2.)
    for b in [[1.], [0., 0.], [1., np.inf]]:
        with pytest.raises(ValueError):
            at.crossing(m, b, Z)
    for d in ['powder', np.zeros(3), Z*1j]:
        with pytest.raises(ValueError):
            at.propagate(m, [-1., 1.], d, 1., max_evaluations=1)
    for opts in [dict(initial=True), dict(initial=2), dict(atol_cm=-1.), dict(rtol=-.1),
                 dict(max_evaluations=0), dict(offset=[0., 1.])]:
        with pytest.raises(ValueError):
            at.propagate(m, [-1., 1.], Z, 1., **opts)
