"""Independent time evolution and thermodynamics of a driven spin."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.linalg import expm

from benchmarks import magrelax_hysteresis as bench
from electrolites import aniso, aniso_tunneling as qt, magrelax as mr

Z = np.array([0., 0., 1.])


def dwell(energy, down, duration, temperature=1.):
    pop = mr.population(energy, down, temperature)
    drive = mr.FieldSweep(temperature, [0., duration], np.zeros((2, 3)),
                          [energy, energy], np.zeros((2, 3, len(energy))),
                          [pop.generator, pop.generator])
    return drive, pop


def test_holds_and_disconnected_blocks():
    e = np.array([0., .1, .2, 1., 2.])
    down = np.zeros((5, 5))
    down[0, 1:3] = [1.7, 2.1]
    down[1, 2], down[3, 4] = 1.1, .5
    drive, p = dwell(e, down, .73)
    start = np.array([.1, .2, .3, .25, .15])
    out = drive.run(start)
    exact = expm(.73*p.generator)
    assert_allclose(drive.propagator(), exact, atol=1.e-14)
    assert_allclose(out.populations[-1], exact @ start)
    assert_allclose(out.work_cm, 0.)
    assert_allclose(out.first_law_error_cm, 0., atol=1.e-14)
    assert out.entropy_production_kb[0] > 0.
    with pytest.raises(ValueError, match='multiple stationary'):
        drive.run(periodic=True)
    periodic = drive.run(start, periodic=True)
    for sl in (slice(0, 3), slice(3, 5)):
        pi = p.equilibrium[sl]
        assert_allclose(periodic.populations[0, sl], pi*(start[sl].sum()/pi.sum()))
    assert_allclose(periodic.populations[-1], periodic.populations[0])
    assert_allclose(periodic.heat_cm, 0., atol=1.e-14)


def test_different_instantaneous_connectivity_and_rare_events():
    # Each node has two closed components. A full period connects all
    # three levels, even when per-cycle changes lie below roundoff at 1.
    e = np.array([0., .3, .8])
    a = np.zeros((3, 3))
    b = np.zeros_like(a)
    a[0, 1], b[1, 2] = 2.e-28, 3.e-26
    p, q = (mr.population(e, w, 1.) for w in (a, b))
    drive = mr.FieldSweep(1., [0., 1., 2.], np.zeros((3, 3)), np.tile(e, (3, 1)),
                          np.zeros((3, 3, 3)), [p.generator, q.generator, p.generator])
    assert p.stationary_count == q.stationary_count == 2
    assert_allclose(drive.run(periodic=True).populations[0], p.equilibrium, rtol=1.e-12)
    # A transient upper level feeds two separate closed states in the
    # limit of Boltzmann underflow. Preserve both absorption weights.
    a *= 0.
    a[0, 2], a[1, 2] = 3., 1.
    drive, _ = dwell([0., 0., 1000.], a, .1)
    out = drive.run([0., 0., 1.], periodic=True)
    assert_allclose(out.populations[0], [.75, .25, 0.])


def test_stiff_propagation_preserves_fast_and_slow_scales():
    w = np.zeros((3, 3))
    w[0, 1], w[1, 2] = 1.e22, 3.
    drive, _ = dwell([0., 0., 0.], w, .3)
    r = drive.run([0., 0., 1.])
    # In the fast-exchange limit the first two states have equal
    # populations and dp2/dt = 3*((1-p2)/2 - p2).
    p2 = (1+2*np.exp(-4.5*.3))/3
    assert_allclose(r.populations[-1], [(1-p2)/2, (1-p2)/2, p2], atol=5.e-14)
    assert_allclose(drive.propagator().sum(axis=0), 1., atol=2.e-15)
    assert np.all(drive.propagator() >= 0.)


def test_debye_limit_power_and_phase():
    target = aniso.MOLAR*aniso.MUB_CM/(3*aniso.KB_CM)*490/(490+2j*np.pi*100)
    loss = -np.pi*1.e-8*target.imag*aniso.MUB_CM/aniso.MOLAR
    a, xa = bench.harmonic(128)
    b, xb = bench.harmonic(256)
    assert abs(xa-target)/abs(xb-target) > 3.9
    assert_allclose((4*xb-xa)/3, target, rtol=1.e-8)
    assert_allclose((4*b.work_cm.sum()-a.work_cm.sum())/3, loss, rtol=1.e-7)
    assert_allclose(b.populations[0], b.populations[-1], atol=2.e-14)
    assert_allclose(b.first_law_error_cm, 0., atol=1.e-18)
    assert_allclose(b.heat_cm.sum(), -b.work_cm.sum(), atol=1.e-17)
    assert b.entropy_production_kb.min() >= -2.e-15
    assert_allclose(b.work_cm.sum()/(aniso.KB_CM*3.), b.entropy_production_kb.sum(), atol=1.e-15)


@pytest.mark.parametrize('temperature', [1.7, 4.2])
def test_v6_independent_scalar_equation(temperature):
    _, coarse, r = bench.v6(temperature, 128)
    a, fine, ref = bench.v6(temperature, 256)
    assert max(abs(coarse-r)) > 3.8*max(abs(fine-ref))
    assert_allclose(fine, ref, atol=8.e-5, rtol=0.)
    assert a.entropy_production_kb.min() > -1.e-13
    assert_allclose(a.energy_cm[-1]-a.energy_cm[0], 0., atol=1.e-14)
    assert a.work_cm.sum() > 0.
    assert_allclose(a.heat_cm.sum(), -a.work_cm.sum(), atol=1.e-12)


def test_iron_direct_raman_and_linear_limit():
    d, r, obs, ac = bench.iron(64, 200, amplitude=1.e-3)
    assert d.gap_bound_cm.min() > .25
    assert d.adiabatic_bound.max() < 1.e-7
    assert_allclose(r.first_law_error_cm, 0., atol=1.e-12)
    assert_allclose(r.populations[0], r.populations[-1], atol=5.e-14)
    assert_allclose(obs, ac, atol=.0002)
    bare, _, _, _ = bench.iron(64, amplitude=1.e-3)
    assert np.max(abs(d.generator-bare.generator)) > 1.
    assert r.work_cm.sum() > 0.
    assert r.entropy_production_kb.min() > -1.e-13
    assert_allclose(r.magnetic_work_cm.sum(), r.work_cm.sum(), rtol=.005)


def test_energy_origin_and_closed_crossing():
    spin, model, ts, b = bench.crossing()
    with pytest.raises(ValueError, match='adiabatic'):
        mr.FieldSweep.from_model(model, 4., ts, b)
    for fields in (b, b[::-1]):
        drive = mr.FieldSweep.from_model(model, 4., ts, fields, tunnels={0: 0})
        p, = drive.passages
        assert p.edge_widths > 15. and p.distortion_bound < 1.e-12
        assert_allclose(p.field_t, 0., atol=1.e-14)
        assert_allclose(p.splitting_cm, .01)
        r = drive.run([1., 0.])
        exact = qt.propagate(spin, fields[:, 2], Z, 3.e7)
        assert_allclose(r.populations[-1], exact.populations, atol=.0001)
        assert_allclose(r.populations[-1, 0], p.adiabatic_probability)
        assert_allclose(r.heat_cm, 0.)
        assert r.work_cm.sum() > 0.
        assert_allclose(r.first_law_error_cm, 0., atol=1.e-14)
    with pytest.raises(ValueError, match='bath too active'):
        _, loud, ts, b = bench.crossing(coupling=.5)
        mr.FieldSweep.from_model(loud, 4., ts, b, tunnels={0: 0})
    with pytest.raises(ValueError):
        _, narrow, ts, b = bench.crossing(edge=.04)
        mr.FieldSweep.from_model(narrow, 4., ts, b, tunnels={0: 0})


def test_exact_crossing_requires_transport_labels():
    op = np.zeros((3, 2, 2))
    op[2] = np.diag([-1., 1.])
    m = mr.SpinPhononModel([0., 0.], [12.], np.zeros((1, 2, 2)), moment=op)
    with pytest.raises(ValueError, match='unresolved gap'):
        mr.FieldSweep.from_model(m, 1., [0., 1.], [-Z, Z])
    with pytest.raises(ValueError, match='degenerate'):
        mr.FieldSweep.from_model(m, 1., [0., 1., 2.], [-Z, Z*0., Z])
    with pytest.raises(ValueError):
        mr.FieldSweep.from_model(m, 1., [0., 1.], [-Z, Z], tunnels={0: 0})
    lab = bench.doublet(1., [0., 1., 2.], np.array([-1., 0., 1.]), 0.)
    r = lab.run([1., 0.])
    assert_array_equal(r.moment_mu_b[:, 2], np.ones(3))
    assert_allclose(r.work_cm, -aniso.MUB_CM)
    assert_allclose(r.magnetic_work_cm, r.work_cm)
    assert_allclose(r.heat_cm, 0.)


def test_invalid_kinetic_models():
    d = bench.doublet(2., [0., 1.], np.array([-.2, .3]), 3.1)
    args = [2., d.times_s, d.fields_t, d.energies_cm, d.moment_mu_b, d.generator]
    for index, value in [(0, 0.), (1, [1., 1.]), (2, np.zeros((2, 2))),
                         (3, np.zeros((2, 3))), (4, np.ones((2, 2))), (5, -d.generator)]:
        bad = args.copy()
        bad[index] = value
        with pytest.raises(ValueError):
            mr.FieldSweep(*bad)
    with pytest.raises(ValueError, match='balance'):
        mr.FieldSweep(*args[:-1], d.generator[::-1])
    with pytest.raises(ValueError, match='matching'):
        d.run(periodic=True)
    for x in ([1., 1.], [-.1, 1.1], [1.], [np.nan, 1.]):
        with pytest.raises(ValueError):
            d.run(x)
    _, m, ts, b = bench.crossing()
    for tunnels in ({-1: 0}, {0: 1}, {True: 0}, [0.]):
        with pytest.raises(ValueError):
            mr.FieldSweep.from_model(m, 1., ts, b, tunnels=tunnels)


def test_remanence_and_coercivity_from_periodic_debye_response():
    r, x = bench.harmonic(256)
    i = r.intercepts(Z)
    amplitude = 1.e-4
    assert_allclose(i.remanent_time_s, [.0025, .0075])
    assert_allclose(i.remanent_mu_b, np.array([-1., 1.])*x.imag*amplitude/aniso.MOLAR)
    assert_allclose(i.coercive_t, np.array([1., -1.])*x.imag*amplitude/abs(x), rtol=1.e-4)
    with pytest.raises(ValueError, match='plateau'):
        r.intercepts([1., 0., 0.])


def test_rare_passage_survives_complement_roundoff():
    speed = 7.e5
    _, model, ts, b = bench.crossing(speed=speed)
    d = mr.FieldSweep.from_model(model, 1., ts, b, tunnels={0: 0})
    step, = d.passages
    assert step.adiabatic_probability == 1.
    assert 0. < d.propagator()[1, 0] < 1.e-17
