"""Charged ADC surfaces, state tracking, IR and Dyson vibrational bands."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, lib, scf
from pyscf.data import nist

from benchmarks import adc_ion_vibration as checks
from electrolites import adc_ion_vibration as iv
from electrolites import adc_population, adc_vibration, uadc_population


@pytest.fixture(scope='module')
def attachment():
    mol = checks.molecule('BeH+', 1.34200347653)
    scanner = checks.scanner(mol, 'ea')
    reference = scanner.as_reference()
    assert isinstance(reference, lib.GradScanner)
    assert reference.e_tot is None and not reference.converged
    e, grad = reference(mol)
    assert reference.converged and scanner.converged
    assert_allclose(grad, 0., atol=1.e-8)
    assert e == reference.e_tot == scanner.result.response.reference_energy
    before = scanner.result
    reference.atmlst = (mol.natm,)
    with pytest.raises(IndexError):
        reference(mol)
    assert scanner.result is before
    initial = scanner.hessian(order=4)
    scanner(checks.molecule('BeH+', 1.31819805372))
    return initial, scanner.hessian()


def test_signed_surface_and_charged_ir(attachment):
    initial, final = attachment
    p, q = initial.point, final.point
    assert p.charge == q.charge == 0 and p.mol.charge == 1
    assert p.energy < p.response.reference_energy
    assert q.energy < p.energy
    assert p.channel == 'both'
    assert_allclose(p.dyson[0], p.dyson[1])
    assert_allclose(q.gradient, 0., atol=1.e-8)
    assert len(initial.samples) == 24
    assert min(s.overlap for s in initial.samples) > .999
    for h in attachment:
        assert checks.covariance(h) < 3.e-6
        assert_allclose(h.relative_hessian+h.reference_hessian, h.hessian, atol=1.e-15)
        assert_allclose(h.relative_apt.sum(axis=0), -np.eye(3), atol=2.e-6)
    for light, heavy in (checks.isotopes(initial, True), checks.isotopes(final)):
        assert light[0] > heavy[0] > 0.
        assert light[1] > heavy[1] > 0.
    with pytest.raises(ValueError, match='stationary'):
        initial.ir()
    with pytest.raises(ValueError, match='stationary'):
        final.band()
    with pytest.raises(ValueError, match='stationary'):
        initial.band(initial)
    with pytest.raises(ValueError, match='same tracked'):
        initial.band(replace(final, point=replace(q, _path=object())))
    with pytest.raises(ValueError, match='same tracked'):
        initial.band(replace(final, point=replace(q, channel='beta')))
    with pytest.raises(ValueError, match='dyson_response'):
        replace(initial, dyson_gram=None).band(operator='dyson')
    with pytest.raises(ValueError, match='operator'):
        initial.band(operator='dipole')
    with pytest.raises(ValueError, match='stable'):
        initial.band(replace(final, hessian=-final.hessian))


@pytest.mark.parametrize('mass', [[9.012, 1.008], [9.012, 2.014]])
def test_two_minima_energies_and_displacements(attachment, mass):
    initial, final = attachment
    p, q = initial.point, final.point
    ah = initial.band(final, mass=mass)
    vg = initial.band(mass=mass)
    assert ah.info['model'] == 'ah' and vg.info['model'] == 'vg'
    assert ah.e00_ev < 0. and vg.e00_ev < 0.
    w = initial.ir(reference=True, mass=mass)['frequency'][0]/nist.HARTREE2WAVENUMBER
    wf = final.ir(mass=mass)['frequency'][0]/nist.HARTREE2WAVENUMBER
    expected = q.energy-p.response.reference_energy+.5*(wf-w)
    assert_allclose(ah.e00_ev, expected*nist.HARTREE2EV, atol=1.e-12)
    mu = np.prod(mass)/sum(mass)*nist.AMU2AU
    delta_r = q.mol.atom_coords()[1, 2]-p.mol.atom_coords()[1, 2]
    k = delta_r*np.sqrt(mu*w)
    assert_allclose(abs(ah.displacement[0]), abs(k), atol=1.e-10)
    assert_allclose(abs(ah.duschinsky), [[1.]])
    # Exact 0 -> 0 for two displaced oscillators of different widths.
    ratio = wf/w
    fc = 2.*np.sqrt(ratio)/(1.+ratio)*np.exp(-ratio*k*k/(1.+ratio))
    assert_allclose(ah.lines(0)['fc_factor'], [fc])
    slope = p.gradient[1, 2]/np.sqrt(mu)
    assert_allclose(vg.e00_ev, (p.response.omega-.5*(slope/w)**2)*nist.HARTREE2EV)
    assert_allclose(abs(vg.displacement), [abs(slope)/w**1.5])
    assert_allclose(ah.pole_strength, p.pole_strength)
    assert abs(q.pole_strength-ah.pole_strength) > .0001


def test_linear_normal_coordinate_dyson_on_real_space_grid(attachment):
    initial, final = attachment
    p = initial.point
    band = initial.band(final, operator='dyson')
    dx = band.info['modes'][0]/np.sqrt(
        nist.AMU2AU*band.frequency[0]/nist.HARTREE2WAVENUMBER)
    _, _, _, grid = checks.independent(p, dx, checks.FIELD)
    assert_allclose(band.dyson_gram, grid, atol=3.e-7, rtol=0.)
    assert_allclose(band.dyson_gram[0, 0], p.pole_strength)
    assert_allclose(2*band.dyson_gram[0, 1], np.sum(dx*initial.pole_derivative), atol=3.e-9)
    lines = band.lines(18)
    assert lines['missing_weight'] < 1.e-12
    assert lines['total_weight'] > p.pole_strength
    for spin in ('alpha', 'beta'):
        component = initial.band(final, channel=spin, operator='dyson')
        assert component.channel == spin
        assert_allclose(2*component.dyson_gram, band.dyson_gram)
        assert_allclose(2*component.lines(18)['weight'], lines['weight'], atol=1.e-15)


def test_scalar_amplitude_and_orthogonal_shape_contribution(attachment):
    initial, final = attachment
    pole = replace(initial, dyson_gram=None).band(final, operator='pole')
    full = initial.band(final, operator='dyson')
    # The radial part of dD is dP/(2 sqrt(P)) in the D/||D|| direction.
    # The perpendicular component contributes only to the quadratic term.
    assert np.linalg.matrix_rank(pole.dyson_gram) == 1
    assert_allclose(pole.dyson_gram[0], full.dyson_gram[0], atol=1.e-9)
    a, b = pole.lines(16), full.lines(16)
    assert_allclose(a['interference'], b['interference'], atol=1.e-9)
    assert np.all(b['quadratic'] >= a['quadratic']-1.e-12)
    assert b['total_weight'] > a['total_weight'] > pole.pole_strength
    slope = pole.dyson_gram[0, 1]/np.sqrt(pole.pole_strength)
    amplitude = (np.sqrt(pole.pole_strength)*a['fc_amplitude']
                 + slope*a['coordinate_amplitude'][:, 0])
    assert_allclose(a['weight'], amplitude**2, atol=1.e-14)


def test_weak_pole_linearization_guards(attachment):
    initial, final = attachment
    with pytest.raises(ValueError, match='positive min_weight'):
        checks.scanner(initial.point.mol, 'ea', min_weight=0.)
    # A user-supplied derivative object can bypass the scanner's weight floor.
    for weight in (0., -1., np.nan, np.inf):
        dark = replace(initial, point=replace(initial.point, weight=weight))
        with pytest.raises(ValueError, match='positive pole strength'):
            dark.band(final, operator='pole')
    tiny = replace(initial, point=replace(initial.point, weight=5.e-324))
    with pytest.raises(ArithmeticError, match='nonfinite pole linearization'):
        replace(tiny, pole_derivative=initial.pole_derivative*1.e6).band(final, operator='pole')
    weak = replace(initial, point=replace(initial.point, weight=1.e-80),
                   pole_derivative=initial.pole_derivative*1.e-40)
    band = weak.band(final, operator='pole')
    assert_allclose(band.dyson_gram[0, 0], 1.e-80, rtol=1.e-14, atol=0.)
    assert np.isfinite(band.lines(12)['weight']).all()


@pytest.mark.parametrize('kind,expected', [('ip', -.08976170), ('ea', -.06581230)])
def test_rehn_lih_si_table_1(kind, expected):
    mol = checks.molecule('LiH', 1.3)
    s = checks.scanner(mol, kind)
    _, g = s(mol)
    assert_allclose(g[1, 2], expected, atol=6.e-9, rtol=0.)
    if kind == 'ip':
        # Even at the same geometry, a 0.023 satellite has a 0.9665
        # normalized overlap with the main pole. The default refuses it.
        center = s.result
        with pytest.raises(RuntimeError, match='ambiguous'):
            s(mol)
        assert s.result is center and not s.converged


def test_no_plus_lowest_ip_and_rejection_of_published_pair():
    # The Rehn SI Table 2 slope matches the next pair. The isolated
    # lower root has the opposite slope. See benchmarks.radc_grad --diagnose.
    mol = gto.M(atom='N 0 0 0; O 0 0 1.3', basis='6-31g', charge=1, verbose=0)
    s = checks.scanner(mol, 'ip', verify_count=True)
    _, gradient = s(mol)
    assert_allclose(s.result.energies[:3], [1.01006300, 1.06188231, 1.06188231],
                    atol=7.e-9, rtol=0.)
    assert_allclose(gradient[1, 2], .08023327, atol=7.e-9, rtol=0.)
    with pytest.raises(ValueError, match='degenerate'):
        checks.scanner(mol, 'ip', index=1)(mol)


def test_signed_dyson_under_rigid_translation_and_arbitrary_phase(monkeypatch):
    mol = checks.molecule('LiH', 1.3)
    s = checks.scanner(mol, 'ip', min_weight=.15)
    s(mol)
    original = iv._solve

    def reversed_phase(*args, **kwargs):
        adc = original(*args, **kwargs)
        if adc.mol.atom_coords()[0, 2] > 0.:
            adc._adc_es.U *= -1
            adc._adc_es.X *= -1
        return adc

    monkeypatch.setattr(iv, '_solve', reversed_phase)
    data = s.directional([[0., 0., 1.]]*2, step=.003, order=4)
    center = s.result
    d = center.dyson
    integrals = mol.intor('int1e_ipovlpip', comp=9)[8]
    norm = np.sum((d @ integrals)*d)
    # Rigid translation changes the function even with fixed AO coefficients.
    assert norm > .5
    assert_allclose(data['dyson_gram'], np.diag([center.weight, norm]), atol=1.e-8)
    assert_allclose(data['pole_derivative'], 0., atol=2.e-9)
    assert_allclose(data['dipole_derivative'], [0., 0., 1.], atol=1.e-8)
    assert_allclose(data['reference_dipole_derivative'], 0., atol=1.e-8)


def test_attachment_crossing_and_buffer():
    high, low = (checks.molecule('BH+', r) for r in (.90, .89))
    # Two alpha orbitals descend through a beta attachment branch.
    s = checks.scanner(high, 'ea')
    s(high)
    p = s.result
    assert p.channel == 'beta' and p.index == 0
    with pytest.raises(RuntimeError, match='crossing'):
        s.directional([[0., 0., 0.], [0., 0., 1.]], step=.02)
    assert s.result is p and s.converged
    s(low)
    q = s.result
    assert q.channel == 'beta' and q.index == 2 and q.overlap > .999
    assert_allclose(q.dyson[0], 0., atol=2.e-10)
    assert_allclose(q.response.delta_occupations, [0., 1.])
    with pytest.raises(ValueError, match='degenerate'):
        checks.scanner(low, 'ea')(low)
    short = iv.Scanner(scf.UHF(high), 'ea', nroots=3, backend='cpu')
    short(high)
    with pytest.raises(RuntimeError, match='buffer'):
        short(low)
    assert short.result.index == 0 and not short.converged


def test_unrestricted_channel_and_cvs_model():
    mol = checks.molecule('BH+', 1.22321046)
    s = checks.scanner(mol, 'ip', fit=True, jk=True, dyson_response=False)
    data = s.hessian()
    assert data.point.channel == 'alpha' and data.point.charge == 2
    assert_allclose(data.point.response.delta_occupations, [-1., 0.])
    assert data.band().channel == 'alpha'
    assert data.dyson_gram is None
    assert_allclose(data.relative_apt.sum(axis=0), np.eye(3), atol=1.e-5)
    for spin in ('beta', 'both'):
        with pytest.raises(ValueError, match='spin channel'):
            data.band(channel=spin)
    cvs = checks.scanner(mol, 'cvs-ip', fit=True, jk=True, core=((0,), (0,)))
    cvs(mol)
    assert cvs.result.channel == 'beta' and cvs.result.charge == 2
    assert_allclose(cvs.result.response.delta_occupations, [0., -1.])
    assert cvs.result.response.omega > 7.
    cvs.core_orbitals = ((1,), (1,))
    with pytest.raises(ValueError, match='changing'):
        cvs(mol)


@pytest.mark.parametrize('uhf,kind,fit,jk', [
    (False, 'ip', False, True), (False, 'ea', False, False), (False, 'cvs-ip', True, True),
    (True, 'ip', True, True), (True, 'ea', False, False), (True, 'cvs-ip', True, False)])
def test_independent_molecular_derivatives(uhf, kind, fit, jk):
    mol = checks.uadc_grad.radical() if uhf else checks.radc_grad.water()
    core = (((0,), (0,)) if uhf else (0,)) if kind == 'cvs-ip' else None
    frozen = None if core else (((0, 1), ()) if uhf else (0, 1))
    options = dict(frozen=frozen, core=core, fit=fit, jk=jk)
    scan = checks.scanner(mol, kind, **options)
    u = np.array([[.2, -.17, .1], [.35, .27, -.56], [-.23, .4, .01]])
    data = scan.directional(u, step=.004, order=4)
    assert scan.result.response.reference_fitted == jk
    assert scan.result.response.correlation_fitted == fit
    errors = checks.errors(scan.result, data, u, **options)
    assert errors['gradient'] < 2.e-7 and errors['curvature'] < 2.e-7
    assert errors['apt'] < 2.e-6 and errors['dyson'] < 3.e-6
    assert errors['pole'] < 2.e-6


@pytest.mark.parametrize('uhf', [True, False])
def test_fitted_transform_and_population_guard(uhf):
    m = checks.uadc_grad.radical() if uhf else checks.radc_grad.water()
    scan = checks.scanner(m, 'ip', fit=True)
    a = scan._solver(adc_vibration._reference(scan.base, m), None)
    assert scan._tracker.update(a).accepted
    # A tracker rechecks the residual but does not reconstruct a population.
    with pytest.raises(NotImplementedError, match='conventional'):
        (uadc_population if uhf else adc_population).solve(a)
    a.with_df = None
    with pytest.raises(ValueError, match='changed'):
        scan._tracker.update(a)


def test_bad_inputs_and_small_space():
    m = checks.radc_grad.water()
    for sector, args in [('ee', {}), ('cvs-ip', {}), ('ip', dict(core_orbitals=(0,))),
                         ('cvs-ip', dict(core_orbitals=(0, 0))),
                         ('cvs-ip', dict(core_orbitals=(0,), frozen=1)),
                         ('cvs-ip', dict(core_orbitals=(5,)))]:
        with pytest.raises(ValueError):
            iv.Scanner(scf.RHF(m), sector, backend='cpu', **args)
    for core in [((0,), (0, 0)), ((1,), ()), ((0,), (4,))]:
        with pytest.raises(ValueError, match='occupied core'):
            iv.Scanner(scf.UHF(checks.uadc_grad.radical()), 'cvs-ip', core_orbitals=core, backend='cpu')
    with pytest.raises(ValueError, match='CVS'):
        iv.Scanner(scf.RHF(m), 'ip', backend='cpu', correlate_core=False)
    with pytest.raises(TypeError, match='CVS'):
        iv.Scanner(scf.RHF(m), 'cvs-ip', core_orbitals=(0,), backend='cpu', include_double_core=0)
    with pytest.raises(ValueError, match='two UHF'):
        iv.Scanner(scf.UHF(checks.uadc_grad.radical()), 'cvs-ip', core_orbitals=(0,))
    with pytest.raises(TypeError, match='dyson_response'):
        iv.Scanner(scf.RHF(m), 'ip', dyson_response=1)
    s = iv.Scanner(scf.RHF(m), 'ea', frozen=(0, 1, 2, 3, 6), backend='cpu', nroots=3)
    with pytest.raises(ValueError, match='dimension'):
        s(m)


def test_tilted_axis_and_shifted_charged_minima(attachment):
    axis = np.array([.1, .3, 1.7])
    axis /= np.linalg.norm(axis)

    def tilted(m):
        displacement = np.linalg.norm(m.atom_coords()[1]-m.atom_coords()[0])*axis
        return m.set_geom_(np.array([np.zeros(3), displacement])+[.31, -.24, .5],
                           unit='Bohr', inplace=False)

    p, q = attachment
    scan = checks.scanner(tilted(p.point.mol), 'ea')
    a = scan.hessian(order=4)
    scan(tilted(q.point.mol))
    b = scan.hessian()
    assert checks.covariance(a) < 1.e-6 and checks.covariance(b) < 5.e-6
    for operator in ('constant', 'pole', 'dyson'):
        base, moved = p.band(q, operator=operator), a.band(b, operator=operator)
        assert_allclose(base.e00_ev, moved.e00_ev, atol=2.e-6, rtol=0.)
        assert_allclose(base.lines(8)['weight'], moved.lines(8)['weight'], atol=3.e-6, rtol=0.)


def test_stationary_saddle_is_excluded_from_band():
    # The symmetric H2O EA stationary point has an unstable mode.
    start = checks.molecule('H2O', [.76064032, .66969739])
    scan = checks.scanner(start, 'ea', fit=True, jk=True, min_weight=.15, dyson_response=False)
    initial = scan.hessian()
    for coords in ([.90, .62], [1.05, .58], [1.21382754, .55437368]):
        scan(checks.molecule('H2O', coords))
    saddle = scan.hessian()
    assert np.max(abs(saddle.point.gradient)) < 1.e-6
    freq = saddle.ir()['all_frequencies']
    assert freq[0] < -1000 < 0 < freq[1]
    with pytest.raises(ValueError, match='stable'):
        initial.band(saddle)


def test_minimal_two_dimensional_ion_and_complete_core_space():
    m = gto.M(atom='H 0 0 0; H 0 0 .75', basis='sto-3g', verbose=0)
    mhf = scf.RHF(m)
    ip = iv.Scanner(mhf, 'ip', backend='cpu', min_weight=.15)
    cv = iv.Scanner(mhf, 'cvs-ip', core_orbitals=(0,), backend='cpu', min_weight=.15)
    ea = iv.Scanner(mhf, 'ea', backend='cpu', min_weight=.15)
    for s in (ip, cv, ea):
        s(m)
        assert s.result.energies.shape == (2,)
        e, pole, _ = checks._reference(m, s.sector[-2:], 0)
        assert_allclose(s.result.energy, e[0], atol=1.e-9)
        assert_allclose(s.result.pole_strength, pole, atol=1.e-9)
    assert_allclose(ip.result.energies, cv.result.energies, atol=1.e-12)
    assert_allclose(ip.result.gradient, cv.result.gradient, atol=1.e-12)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'cvs-ip'])
def test_unrestricted_one_beta_occupied(kind):
    m = gto.M(atom='Li 0 0 0; H 0 0 1.55', charge=1, spin=1, basis='sto-3g', verbose=0)
    core = ((0,), (0,)) if kind == 'cvs-ip' else None
    scan = iv.Scanner(scf.UHF(m), kind, core_orbitals=core, backend='cpu')
    scan(m)
    p = scan.result
    e, pole, d = checks._reference(m, kind[-2:], 0, core=core)
    assert_allclose(p.energy, e[0], atol=1.e-9)
    assert_allclose(p.pole_strength, pole, atol=1.e-9)
    assert_allclose(p.dyson*np.sign(np.sum(d*p.dyson)), d, atol=1.e-8, rtol=0.)


def test_tight_core_motion_and_kinetic_energy_sum():
    """A rigid translation's sum of squared derivatives equals twice the kinetic energy."""
    from types import SimpleNamespace

    m = checks.radc_grad.water('cc-pvdz')
    mf, _ = checks.radc_grad.reference(m)
    d = np.stack([mf.mo_coeff[:, 0]]*2)
    p = SimpleNamespace(mol=m, dyson=d)
    axes = np.repeat(np.eye(3)[:, None, :], m.natm, axis=1)
    g = iv._gram(p, axes, np.zeros((3, 2, m.nao)))
    assert_allclose(g[0], [2., 0., 0., 0.], atol=1.e-12)
    kinetic = np.sum((d @ m.intor_symmetric('int1e_kin'))*d)
    assert_allclose(np.trace(g[1:, 1:]), 2*kinetic, atol=1.e-10, rtol=0.)
    u = np.random.default_rng(120016).normal(size=(3, 3))
    u = u[0]/np.linalg.norm(u)
    exact = u @ g[1:, 1:] @ u
    errors = []
    for h in (.005, .001):
        shifted = [m.set_geom_(m.atom_coords()+k*h*u, unit='Bohr', inplace=False) for k in (-2, -1, 1, 2)]
        weights = np.array([1., -8., 8., -1.])/(12*h)
        overlap = np.array([[np.sum((d @ gto.intor_cross('int1e_ovlp', a, b))*d)
                             for a in shifted] for b in shifted])
        errors.append(abs(weights @ overlap @ weights - exact))
    assert errors[0] > 1.e-5 and errors[1] < 2.e-7


def test_core_window_cannot_cut_a_satellite_multiplet():
    m = checks.molecule('LiH', 1.55)
    opts = dict(backend='cpu', core_orbitals=(0,), min_weight=.15)
    with pytest.raises(ValueError, match='degenerate CVS group'):
        iv.Scanner(scf.RHF(m), 'cvs-ip', nroots=4, **opts)(m)
    states = []
    for n in (3, 7):
        s = iv.Scanner(scf.RHF(m), 'cvs-ip', nroots=n, **opts)
        s(m)
        states.append(s.result)
    assert_allclose(states[0].energy, states[1].energy, atol=1.e-10)
    assert_allclose(states[0].gradient, states[1].gradient, atol=1.e-9)
