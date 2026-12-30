"""Isolated EE-ADC(2) path, vibrational analysis and failure modes on CPU."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, lib, scf

from benchmarks import adc_df, adc_vibration as controls, radc_grad, uadc_grad
from electrolites import adc_vibration as av, vibronic


@pytest.fixture(scope='module')
def lih():
    scan = controls.scanner(controls.diatomic('Li', 1.6), 0)
    controls._bond(scan, 'Li', True)
    ground = scan.hessian(order=2)
    scan(controls.diatomic('Li', 1.7530168384))
    return ground, scan.hessian(order=4)


def test_stationary_and_isotopes(lih):
    ground, excited = lih
    assert np.max(abs(excited.point.gradient)) < 1.e-7
    assert len(excited.samples) == 24
    assert min(s.overlap for s in excited.samples) > .999
    assert max(s.root_residual for s in excited.samples) < 1.e-9
    assert max(controls.covariance(excited)) < 2.e-6
    assert max(excited.asymmetry, excited.reference_asymmetry) < 1.e-6
    light, heavy = controls._projections(excited)
    assert light[0] > heavy[0] > 0.
    assert light[1] > heavy[1] > 0.
    assert_allclose(excited.relative_hessian + excited.reference_hessian, excited.hessian,
                    atol=1.e-15, rtol=0.)
    assert_allclose(excited.relative_apt + excited.reference_apt, excited.apt,
                    atol=1.e-15, rtol=0.)
    assert ground.ir(reference=True)['frequency'].shape == (1,)
    with pytest.raises(ValueError, match='stationary'):
        ground.ir()
    with pytest.raises(ValueError, match='stationary'):
        excited.vibronic(grid=[1., 2.])
    with pytest.raises(ValueError, match='mass'):
        excited.ir(mass=[1., -1.])


@pytest.mark.parametrize('two_minima', [False, True])
def test_vibronic_interface(lih, two_minima):
    ground, excited = lih
    p, q = ground.point, excited.point
    options = dict(grid=np.linspace(5000., 60000., 401), gamma=200., temperature=0.)
    ht = ground.ir(reference=True)['transition_derivative']
    if two_minima:
        expected = vibronic.adiabatic_hessians(
            p.mol, ground.reference_hessian, q.mol, excited.hessian,
            q.energy-p.response.reference_energy, p.transition_dipole,
            dipole_derivative=ht, **options)
    else:
        expected = vibronic.vertical_gradient(
            p.mol, ground.reference_hessian, p.response.omega, p.gradient,
            p.transition_dipole, dipole_derivative=ht, **options)
    second = excited if two_minima else None
    actual = ground.vibronic(second, **options)
    for key in ('e00', 'displacement', 'dipole_derivative', 'absorption', 'radiative_rate'):
        assert_allclose(actual[key], expected[key], rtol=1.e-12, atol=1.e-12)
    fc = ground.vibronic(second, ht=False, **options)
    assert_allclose(actual['absorption_fc'], fc['absorption'], rtol=1.e-10, atol=1.e-9)
    assert np.linalg.norm(actual['absorption_ht']) > 1.
    from dataclasses import replace
    unrelated = replace(excited, point=replace(q, _path=object()))
    with pytest.raises(ValueError, match='same tracked scanner'):
        ground.vibronic(unrelated, **options)


@pytest.mark.parametrize('uhf', [False, True])
def test_physical_host_window_packed_pair_collision(uhf):
    """Three active occupied and two virtual, also for alpha in NH2."""
    mol = uadc_grad.radical() if uhf else radc_grad.water()
    frozen = ((0, 1), ()) if uhf else (0, 1)
    scan = controls.scanner(mol, 0, frozen=frozen)
    scan(mol)
    p = scan.result
    e, mu = controls._reference(mol, 0, fit=False, jk=False, frozen=frozen)
    assert_allclose([p.energy, p.response.reference_energy], e, atol=1.e-8, rtol=0.)
    assert_allclose(p.transition_dipole, np.sign(mu @ p.transition_dipole)*mu, atol=1.e-8)
    assert p.response.root_residual < 1.e-9


@pytest.mark.parametrize('jk', [False, True])
def test_fitted_unrestricted_tracker_and_signed_moment(jk):
    mol = uadc_grad.radical()
    scan = controls.scanner(mol, 0, fit=True, jk=jk)
    scan(mol)
    p = scan.result
    assert p.response.correlation_fitted and p.response.reference_fitted == jk
    ref = adc_df.independent(scan.base, adc_df.ao_fit(mol), 'ee', nroots=3)
    actual = scan._tracker._reference.moments[0]
    phase = np.sign(np.vdot(ref.transition[:, 0], actual))
    assert_allclose(actual, phase*ref.transition[:, 0], atol=2.e-10, rtol=0.)
    assert_allclose(p.energies, ref.energy, atol=2.e-10, rtol=0.)
    assert_allclose(p.transition_dipole, -phase*ref.mu[0], atol=2.e-10, rtol=0.)
    moved = mol.atom_coords()
    moved[1, 0] += .003
    scan(mol.set_geom_(moved, unit='Bohr', inplace=False))
    assert scan.result.overlap > .999


def test_dark_state_uses_density_phase(monkeypatch):
    mol = gto.M(atom='O 0 0 0; H 0 .76 .58; H 0 -.76 .58', basis='sto-3g', verbose=0)
    scan = controls.scanner(mol, 1)
    scan(mol)
    center = scan.result
    assert np.linalg.norm(center.transition_dipole) < 1.e-10
    assert center.weight > .5
    u = np.zeros((mol.natm, 3))
    u[1, 2] = 1.
    ref = scan.directional(u)
    assert abs(ref['transition_derivative'][0]) > 1.e-3
    original = av._solve

    def reversed_phase(*args, **kwargs):
        adc = original(*args, **kwargs)
        es = adc._adc_es
        if es.mol.atom_coords()[1, 2] > mol.atom_coords()[1, 2]:
            es.U[:, 1] *= -1.
            es.X[1] *= -1.
        return adc

    monkeypatch.setattr(av, '_solve', reversed_phase)
    actual = scan.directional(u)
    assert actual['samples'][1].phase == -ref['samples'][1].phase
    assert_allclose(actual['transition_derivative'], ref['transition_derivative'], atol=1.e-10)
    assert scan.result is center


def test_transactional_solver_and_failed_displacement(monkeypatch):
    mf = scf.RHF(radc_grad.water()).run(conv_tol=1.e-12)
    coords = mf.mol.atom_coords()
    original = mf.mo_coeff.copy()
    scan = av.Scanner(mf, backend='cpu', nroots=4)
    assert isinstance(scan, lib.GradScanner)
    energy, gradient = scan(mf.mol)
    center = scan.result
    assert energy == scan.e_tot and scan.converged
    assert_allclose(gradient, center.gradient)
    assert_allclose(mf.mo_coeff, original)
    assert_allclose(mf.mol.atom_coords(), coords)
    with pytest.raises(RuntimeError, match='poor EE or HF'):
        scan.directional(np.ones_like(coords), min_overlap=1.)
    assert scan.result is center and scan.converged
    with monkeypatch.context() as context:
        def reject(*args, **kwargs):
            raise RuntimeError('mock gradient failure')
        context.setattr(av.radc_grad, 'kernel', reject)
        with pytest.raises(RuntimeError, match='mock gradient'):
            scan(mf.mol.set_geom_(coords + .001, unit='Bohr', inplace=False))
        assert scan.result is center and not scan.converged
        with pytest.raises(RuntimeError, match='retry'):
            scan.hessian()
    assert_allclose(scan(mf.mol)[0], energy, atol=1.e-9, rtol=0.)
    assert scan.result.overlap > .999999
    assert_allclose(scan.result.transition_dipole, center.transition_dipole, atol=1.e-9)
    scan.atmlst = (2, 0)
    assert_allclose(scan(mf.mol)[1], gradient[[2, 0]], atol=1.e-9)
    previous = scan.result
    scan.atmlst = (mf.mol.natm,)
    with pytest.raises(IndexError):
        scan(mf.mol)
    assert scan.result is previous and not scan.converged
    scan.atmlst = None
    far = mf.mol.set_geom_(coords+8., unit='Bohr', inplace=False)
    with pytest.raises(RuntimeError, match='HF space'):
        scan(far)
    with pytest.raises(ValueError, match='basis'):
        scan(radc_grad.water('6-31g'))


@pytest.mark.parametrize('index,kwargs', [
    (-1, {}), (True, {}), (1, dict(nroots=2)), (0, dict(nroots=1)),
    (0, dict(backend='accelerator')), (0, dict(frozen=[1, 1])),
    (0, dict(frozen=[-1])), (0, dict(frozen=True)), (0, dict(origin=[1., 2.])),
    (0, dict(orbital_threshold=1.1)), (0, dict(degeneracy_tol=0.)),
    (0, dict(min_weight=0.)), (0, dict(root_tol=np.inf)), (0, dict(z_tol=np.nan))])
def test_invalid_input(index, kwargs):
    with pytest.raises(ValueError):
        av.Scanner(scf.RHF(radc_grad.water()), index, **kwargs)


def test_degenerate_buffer_failed_candidate_and_unsupported(monkeypatch):
    mol = controls.diatomic('Li', 1.6)
    with pytest.raises(ValueError, match='isolated root'):
        av.Scanner(scf.RHF(mol), 1, backend='cpu')(mol)
    with pytest.raises(ValueError, match='auxiliary'):
        av.Scanner(scf.RHF(mol), backend='cpu', auxbasis='')
    with pytest.raises(NotImplementedError, match='RHF or UHF'):
        av.Scanner(dft.RKS(mol))
    ion = gto.M(atom='H 0 0 0; H 0 0 1', spin=1, charge=1, basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='each spin'):
        av.Scanner(scf.UHF(ion))
    scan = controls.scanner(mol, 0)
    for kwargs in [dict(step=0.), dict(step=np.inf), dict(order=3), dict(min_overlap=1.1)]:
        with pytest.raises(ValueError):
            scan.hessian(**kwargs)
    for bad in [np.zeros((2, 3)), np.zeros(6), np.full((2, 3), np.nan)]:
        with pytest.raises(ValueError):
            scan.directional(bad)
    original = av._solve

    def corrupt_candidate(*args, **kwargs):
        adc = original(*args, **kwargs)
        adc._adc_es.E[-1] += .001
        return adc

    monkeypatch.setattr(av, '_solve', corrupt_candidate)
    with pytest.raises(RuntimeError, match='residual'):
        scan(mol)
    assert scan.result is None


@pytest.mark.parametrize('uhf', [False, True])
def test_jkfit_does_not_select_correlation_fit(uhf):
    mol = uadc_grad.radical() if uhf else radc_grad.water()
    scan = controls.scanner(mol, 0, jk=True)
    scan(mol)
    p = scan.result
    assert p.response.reference_fitted and not p.response.correlation_fitted
    e, mu = controls._reference(mol, 0, fit=False, jk=True)
    assert_allclose([p.energy, p.response.reference_energy], e, atol=1.e-8, rtol=0.)
    assert_allclose(p.transition_dipole, np.sign(mu @ p.transition_dipole)*mu, atol=1.e-8)


def test_bh_plus_crossing_and_buffer_rejection():
    """One sigma branch passes through the pi pair in ascending energy order."""
    near, far = [controls.diatomic('B', x) for x in (1.4, 1.35)]
    scan = av.Scanner(scf.UHF(near), 2, backend='cpu', nroots=6)
    scan(near)
    assert scan.result.index == 2
    central = scan.result
    stretch = np.zeros((2, 3))
    stretch[1, 2] = 1.
    with pytest.raises(RuntimeError, match='crossing'):
        scan.directional(stretch, step=.095)
    assert scan.result is central and scan.converged
    scan(far)
    assert scan.result.index == 4 and scan.result.overlap > .99
    assert scan.result.transition_dipole @ central.transition_dipole > 0.
    short = av.Scanner(scf.UHF(near), 2, backend='cpu', nroots=5)
    short(near)
    with pytest.raises(RuntimeError, match='buffer root'):
        short(far)
    assert short.result.index == 2 and not short.converged
    short(near)
    assert short.result.overlap > .999999


@pytest.mark.parametrize('name,fit', [('H2O', False), ('NH2', True)])
def test_independent_energy_field_and_isr_differences(name, fit):
    mol = radc_grad.water() if name == 'H2O' else uadc_grad.radical()
    opts = dict(fit=fit, jk=fit, frozen=((0,), ()) if mol.spin else (0,))
    scan = controls.scanner(mol, 0, **opts)
    motion = np.array([[.02, .35, -.24], [.18, -.61, .17], [-.33, .04, .23]])
    field = np.array([.034, -.015, .04])
    data = scan.directional(motion, step=.004, order=4)
    error = controls.errors(scan.result, data, motion, field, **opts)
    assert error['curvature'] < 1.e-7
    assert error['apt'] < 1.e-6
    assert error['transition'] < 1.e-6


@pytest.mark.parametrize('uhf', [False, True])
def test_scanner_model_and_independent_count(monkeypatch, uhf):
    from electrolites import radc_count, uadc_count
    mol = uadc_grad.radical() if uhf else radc_grad.water()
    counter = uadc_count if uhf else radc_count
    scan = av.Scanner((scf.UHF if uhf else scf.RHF)(mol), verify_count=True, backend='cpu')
    scan(mol)
    point = scan.result
    with monkeypatch.context() as context:
        context.setattr(counter, 'below', lambda *args: {'count': [0, 2]})
        with pytest.raises(RuntimeError, match='root count'):
            scan(mol)
    assert scan.result is point and not scan.converged
    scan.auxbasis = adc_df.RI
    with pytest.raises(ValueError, match='new scanner'):
        scan(mol)


@pytest.mark.parametrize('uhf', [False, True])
def test_distorted_polyatomic_cartesian_response(uhf):
    """Rotational covariance includes the total gradient away from a minimum."""
    mol = uadc_grad.radical() if uhf else radc_grad.water()
    s = controls.scanner(mol, 0, fit=uhf, jk=uhf)
    r = s.hessian(order=4)
    assert len(r.samples) == 12*mol.natm
    assert max(controls.covariance(r)) < 2.e-6
    assert max(r.asymmetry, r.reference_asymmetry) < 1.e-6
    u = np.array([[.2, -.13, .32], [-.11, .13, .51], [.41, .24, -.26]])
    probe = s.directional(u, order=4)
    for tensor, key in [(r.hessian, 'gradient_derivative'),
                        (r.reference_hessian, 'reference_gradient_derivative')]:
        assert_allclose(np.einsum('ax,abxy->by', u, tensor), probe[key], atol=2.e-6, rtol=0.)
    for tensor, key in [(r.apt, 'dipole_derivative'),
                        (r.reference_apt, 'reference_dipole_derivative'),
                        (r.transition_derivative, 'transition_derivative')]:
        assert_allclose(np.einsum('ax,axy->y', u, tensor), probe[key], atol=2.e-6, rtol=0.)
    assert r.ir(stationarity_tol=None)['all_frequencies'].shape == (3,)


def test_rotated_translated_hessian_and_dipoles(lih):
    from scipy.spatial.transform import Rotation

    _, center = lih
    p = center.point
    rot = Rotation.from_rotvec([.31, -.26, .61]).as_matrix()
    xyz = p.mol.atom_coords() @ rot.T + [.2, -.71, .5]
    moved = p.mol.set_geom_(xyz, unit='Bohr', inplace=False)
    rotated = controls.scanner(moved, 0).hessian(order=4)
    phase = np.sign(rotated.point.transition_dipole @ rot @ p.transition_dipole)
    for key in ('hessian', 'reference_hessian', 'apt', 'reference_apt', 'transition_derivative'):
        expected = rot @ getattr(center, key) @ rot.T
        if key == 'transition_derivative':
            expected *= phase
        assert_allclose(getattr(rotated, key), expected, atol=2.e-7, rtol=0.)
    assert_allclose(rotated.ir()['frequency'], center.ir()['frequency'], atol=.001, rtol=0.)
    assert_allclose(rotated.ir()['ir_intensity'], center.ir()['ir_intensity'], atol=.001, rtol=0.)
