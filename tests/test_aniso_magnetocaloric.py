"""Partition limits, reversible paths and independent magnetocaloric checks."""
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import quad, trapezoid
from scipy.linalg import expm
from scipy.optimize import brentq

from benchmarks.aniso_magnetocaloric import DATA, compare, gd_analytic, gd_pair, materials
from benchmarks.aniso_zeeman import model, replay
from electrolites import aniso, aniso_magnetocaloric as mc
from electrolites.aniso import KB_CM, MUB_CM, SpinOrbitModel
from electrolites.aniso_magnetocaloric import J_MOL, R

X, Y, Z = np.eye(3)


def half(g=2.):
    s = aniso._spin(.5)
    return SpinOrbitModel([0., 0.], s, (np.broadcast_to(g, 3)-aniso.GE)[:, None, None]*s)


def test_doublet_signed_field_and_broadcast():
    g = 2.13
    fields = np.array([0., -1.3, 1.3, .2])
    t = np.array([.9, 3.1, 67.])[:, None]
    x = g*MUB_CM*fields/(2*KB_CM*t)
    r = mc.thermodynamics(half(g), t, fields, orientation=[1., 2., 3.])
    expected = np.log(2*np.cosh(x))
    assert_allclose(r.magnetic_entropy_j_mol_k, R*(expected-x*np.tanh(x)))
    assert_allclose(r.heat_capacity_j_mol_k, R*(x/np.cosh(x))**2)
    assert_allclose(r.moment_mu_b, .5*g*np.tanh(x), atol=1.e-14)
    assert_allclose(r.free_energy_j_mol, -R*t*expected)
    assert_allclose(r.internal_energy_j_mol, -R*t*x*np.tanh(x), atol=1.e-14)
    assert_allclose(r.dm_dt_mu_b_k, -.5*g*x/t/np.cosh(x)**2, atol=1.e-14)
    assert_allclose(r.isentropic_slope_k_t[:, 1:], t/fields[1:])
    assert np.isnan(r.isentropic_slope_k_t[:, 0]).all()
    assert_allclose(r.residual_entropy_j_mol_k[:, 0], R*np.log(2))
    assert_array_equal(r.residual_entropy_j_mol_k[:, 1:], 0.)


@pytest.mark.parametrize('t', [1.e-8, .01, .8, 11., 1.e8, 1.e12])
def test_adiabatic_b_over_t_plateaus_and_high_temperature_entropy(t):
    # Includes cases where both endpoint entropies round to zero or R ln(2).
    m = half()
    r = mc.adiabatic(m, t, 2., [-.7, 1., 2., 5.7], orientation=Z)
    assert_array_equal(r.status, 'ok')
    assert_allclose(r.final_temperature, t*abs(r.final_field_t)/2., rtol=2.e-12, atol=0.)
    assert_allclose(r.entropy_error_j_mol_k, 0., atol=1.e-12)
    if t >= 1.e8:
        ds = mc.isothermal(m, t, 1., 2., orientation=Z)
        assert_allclose(ds, -1.5*R*(MUB_CM/(KB_CM*t))**2, rtol=1.e-12, atol=0.)


def test_residual_entropy_unreachable_and_nonunique():
    m = half()
    r = mc.adiabatic(m, 1., [0., 1., 0.], [0., 0., 1.], orientation=Z)
    assert_array_equal(r.status, ['nonunique', 'below_floor', 'infinite_limit'])
    assert np.isnan(r.final_temperature).all()
    assert r.target_entropy_j_mol_k[1] < r.final_residual_entropy_j_mol_k[1]
    # A flat magnetic spectrum can still exchange heat with the lattice.
    lat = mc.CubicLattice(.4)
    assert_allclose(mc.adiabatic(m, .5, 0., 0., lattice=lat).final_temperature, .5)
    # A partially degenerate final state with residual entropy R ln(2).
    op = np.zeros((3, 3, 3))
    op[2] = np.diag([0., -1., 1.])/MUB_CM
    m = SpinOrbitModel([0., 1., 1.], 0.*op, op)

    def offset(t):
        p = np.exp(-np.array([0., 1., 1.])/(KB_CM*t))
        p /= p.sum()
        return -p @ np.log(p) - np.log(2.)

    boundary = brentq(offset, .2, 4., xtol=1.e-15)
    r = mc.adiabatic(m, boundary*np.array([.8, 1., 1.2]), 0., 1., orientation=Z)
    assert_array_equal(r.status, ['below_floor', 'zero_limit', 'ok'])
    assert_allclose(r.final_residual_entropy_j_mol_k, R*np.log(2.))
    assert abs(r.entropy_error_j_mol_k[-1]) < 1.e-12
    # At the crossing the field raises the entropy (inverse effect).
    assert mc.isothermal(m, .1, 0., 1., orientation=Z) > 5.


def test_rotation_common_temperature_and_fixed_grains():
    m = half([1., 2., 5.])
    rot = mc.adiabatic(m, 1.5, 2., 2., orientation=X, final_orientation=Z)
    assert_allclose(rot.final_temperature, 7.5)
    ds = mc.isothermal(m, 1.5, 2., 2., orientation=X, final_orientation=Z)
    assert_allclose(ds, mc.isothermal(m, 1.5, 2., 10., orientation=X))
    # Grains remain in thermal contact. Compare to explicit entropy averaging.
    cl = model(replay()[0]['cobalt'])
    ad = mc.adiabatic(cl, 4.5, 5.625, .125, orientation='xyz')
    ti, tf = ad.initial_temperature, ad.final_temperature
    separate, initial, final = [], [], []
    for n in np.eye(3):
        separate.append(mc.adiabatic(cl, ti, 5.625, .125, orientation=n).final_temperature)
        initial.append(mc.thermodynamics(cl, ti, 5.625, orientation=n).entropy_j_mol_k)
        final.append(mc.thermodynamics(cl, tf, .125, orientation=n).entropy_j_mol_k)
    assert abs(tf-np.mean(separate)) > .001
    assert_allclose(np.mean(initial), np.mean(final), atol=1.e-10)
    assert_allclose(tf, .12248355296, atol=1.e-10)
    back = mc.adiabatic(cl, tf, .125, 5.625, orientation='xyz')
    assert_allclose(back.final_temperature, ti, atol=2.e-10)


def test_axial_powder_against_continuous_integral():
    m = half([1., 1., 4.])
    t, b = 1.9, 2.1

    def entropy(z):
        x = np.sqrt(1.+15*z*z)*b*MUB_CM/(2*KB_CM*t)
        return R*(np.log(2*np.cosh(x))-x*np.tanh(x))

    reference = quad(entropy, 0., 1., epsabs=1.e-12, epsrel=1.e-12)[0]
    powder = mc.thermodynamics(m, t, b, order=53)
    assert_allclose(powder.entropy_j_mol_k, reference, rtol=0., atol=1.e-11)
    xyz = mc.thermodynamics(m, t, b, orientation='xyz')
    assert abs(reference-xyz.entropy_j_mol_k) > .2
    assert_allclose(powder.moment_mu_b, m.powder(t, b, order=17)[0], atol=1.e-6)


@pytest.mark.parametrize('lattice', [None, mc.CubicLattice(.015), mc.Debye(60., 6.)])
def test_thermodynamic_derivatives_noncommuting(lattice):
    rng = np.random.default_rng(80)
    op = rng.standard_normal((3, 5, 5))+1j*rng.standard_normal((3, 5, 5))
    op = .5*(op+op.conj().swapaxes(-1, -2))
    m = SpinOrbitModel([0., 0., 1., 2.8, 7.4], np.zeros_like(op), op)
    n = np.array([2., -1., 2.])/3
    t, b, h = 4.3, 2.14, .0007
    opts = dict(orientation=n, lattice=lattice)
    x = mc.thermodynamics(m, t, b, **opts)
    tscan = mc.thermodynamics(m, [t-h, t+h], b, **opts)
    bscan = mc.thermodynamics(m, t, [b-h, b+h], **opts)

    def derivative(y):
        return (y[1]-y[0])/(2*h)

    assert_allclose(-derivative(tscan.free_energy_j_mol), x.entropy_j_mol_k, atol=5.e-7)
    assert_allclose(derivative(tscan.internal_energy_j_mol), x.heat_capacity_j_mol_k, atol=2.e-7)
    assert_allclose(t*derivative(tscan.entropy_j_mol_k), x.heat_capacity_j_mol_k, atol=2.e-7)
    assert_allclose(-derivative(bscan.free_energy_j_mol)/J_MOL, x.moment_mu_b, atol=5.e-8)
    assert_allclose(derivative(tscan.moment_mu_b), x.dm_dt_mu_b_k, atol=5.e-8)
    assert_allclose(derivative(bscan.entropy_j_mol_k)/J_MOL, x.dm_dt_mu_b_k, atol=5.e-8)
    sweep = mc.adiabatic(m, t, b, [b-h, b+h], **opts)
    assert_allclose(derivative(sweep.final_temperature), x.isentropic_slope_k_t, atol=1.e-7)
    # Integrate an independent finite difference on matrix-exponential moments.
    a = np.einsum('a,aij->ij', n, op)

    def moment(bias, temp):
        rho = expm(-(np.diag(m.energies_cm)+bias*MUB_CM*a)/(KB_CM*temp))
        return -J_MOL*(np.trace(rho @ a)/np.trace(rho)).real

    integral = quad(lambda bias: (moment(bias, t+h)-moment(bias, t-h))/(2*h), -.5, b)[0]
    assert_allclose(integral, mc.isothermal(m, t, -.5, b, orientation=n), atol=2.e-7)


def test_debye_oscillator_integral_cubic_limit_and_total_adiabatic_temperature():
    theta, modes = 67., 6.
    lattice = mc.Debye(theta, modes)
    t = np.array([.5, 1.3, 2., 11., 300., 1.e8])
    r = mc.thermodynamics(half(), t, 1., lattice=lattice)
    beta = 4*np.pi**4*modes*R/(5*theta**3)
    assert_allclose(r.lattice_heat_capacity_j_mol_k[:2], beta*t[:2]**3, rtol=1.e-13)
    assert_allclose(r.lattice_entropy_j_mol_k[:2], beta*t[:2]**3/3, rtol=1.e-13)
    assert_allclose(r.lattice_heat_capacity_j_mol_k[-1], modes*R, rtol=1.e-12)
    for temp, s, c in zip(t, r.lattice_entropy_j_mol_k, r.lattice_heat_capacity_j_mol_k):
        x = theta/temp

        def s_mode(u):
            return u/np.expm1(u)-np.log(-np.expm1(-u))

        def c_mode(u):
            return (u/(2*np.sinh(u/2)))**2

        for f, actual in ((s_mode, s), (c_mode, c)):
            value = 3*modes*R*quad(lambda y: y*y*f(y*x), 0., 1., epsabs=1.e-14)[0]
            assert_allclose(value, actual, atol=1.e-11)
    ad = mc.adiabatic(half(), 3., 0., 1., lattice=lattice)
    assert ad.status == 'ok' and ad.final_temperature > 3.
    back = mc.adiabatic(half(), ad.final_temperature, 1., 0., lattice=lattice)
    assert back.status == 'ok'
    assert_allclose(back.final_temperature, 3., atol=2.e-11)


def test_dimer_spectrum_ground_multiplet_and_capacity_integral():
    m = gd_pair()
    b = np.array([-1., 0., 1., 4.])
    ref = np.stack([m.levels(field*Z) for field in b])
    assert_allclose(gd_analytic(b), ref, atol=5.e-14)
    r = mc.thermodynamics(m, .001, 0., orientation=Z)
    assert_allclose(r.entropy_j_mol_k, R*np.log(15.))
    assert_allclose(r.residual_entropy_j_mol_k, R*np.log(15.))
    # Integral of the zero-field Schottky anomaly in log temperature.
    h = np.linspace(np.log(.001), np.log(1.e5), 1001)
    scan = mc.thermodynamics(m, np.exp(h), 0., orientation=Z)
    assert_allclose(trapezoid(scan.heat_capacity_j_mol_k, x=h), R*np.log(64./15.), atol=2.e-9)
    cold = mc.adiabatic(m, .2, 5., 0., orientation=Z)
    assert cold.status == 'below_floor' and np.isnan(cold.delta_temperature)


def test_native_maxwell_and_spectra():
    saved = json.loads(DATA.read_text())
    reports = dict(compare(saved))
    assert len(reports) == 6
    cobalt = [k for k in reports if not k.startswith('gd')]
    assert sum(np.size(saved['cases'][k]['moment']) for k in cobalt) == 3216
    for name in cobalt:
        r = reports[name]
        assert r['maxwell'] < (2.1e-5 if name.endswith('89') else 6.9e-5), name
        assert r['endpoint'] < 2.e-6 and r['powder_error'] < 6.1e-6
    for name in ('gd2', 'gd_free'):
        r = reports[name]
        assert r['energy'] < 3.8e-5 and r['entropy'] < 1.2e-5 and r['moment'] < 5.1e-6
    # Regression of the specified models, not a fit to measured values.
    values = list(materials())
    assert_allclose([r[3] for r in values], [58.19173, 42.32721, 41.35743, 33.48999], atol=6.e-6)
    assert all(row[3] > row[4] for row in values)


@pytest.mark.parametrize('options', [dict(field=np.nan), dict(temperature=0.), dict(lattice=-1.),
                                     dict(order=13), dict(orientation=[0., 0., 0.])])
def test_invalid(options):
    kw = dict(field=1., temperature=2.)
    kw.update(options)
    with pytest.raises(ValueError):
        mc.thermodynamics(half(), **kw)


def test_noncanonical_correction_and_bad_paths():
    a = aniso.Center(SpinOrbitModel([0., 1., 2.], *[np.zeros((3, 3, 3))]*2), 2)
    with pytest.raises(ValueError, match='canonical'):
        mc.thermodynamics(aniso.couple([a, a]), 1., 1.)
    with pytest.raises(ValueError, match='two specific'):
        mc.adiabatic(half(), 1., 0., 1., final_orientation='xyz')
    with pytest.raises(ValueError):
        mc.Debye(0.)
    with pytest.raises(ValueError):
        mc.CubicLattice(-.4)
