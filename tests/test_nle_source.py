"""NLE source equations, discrete traces and independent first and second variations."""
import json

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.isodensity_hessian import stretch
from benchmarks.moist import DATA, model
from benchmarks.nle_source import WATER, RADICAL, build, probe
from electrolites import drop, isodensity_hessian as iso, moist, nle_hessian as nle, pressure
from test_isodensity_surface import joint


def molecule(spin=0):
    return gto.M(atom=RADICAL if spin else WATER, spin=spin, basis='sto-3g', verbose=0)


def medium(mol, cavity='DROP', *, point=False, source='mixed', eps=20., high=1.9, length=7.):
    return moist.Continuum(mol, 'NLE', eps, eps_inf=high, correlation_length=length,
                            nle_source=source, cavity=cavity, point_potential=point,
                            lebedev_order=11)


def test_sources_and_private_references():
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    default, old, new = (medium(mol, source=s) for s in (None, 'potential', 'mixed'))
    assert default.settings() == old.settings()
    assert new.settings()['nle_source'] == 'mixed'
    e0, v0 = default.kernel(dm)
    e1, v1 = old.kernel(dm)
    e2, v2 = new.kernel(dm)
    assert e0 == e1
    np.testing.assert_array_equal(v0, v1)
    assert abs(e1-e2) > 1.e-7 and abs(v1-v2).max() > 1.e-7
    for bad in ('', 'field', 'POTENTIAL', True):
        with pytest.raises(ValueError, match='nle_source'):
            medium(mol, source=bad)
    with pytest.raises(ValueError, match='nle_source'):
        moist.Continuum(mol, nle_source='mixed')
    with pytest.raises(NotImplementedError, match='mixed'):
        nle.fixed_derivatives(dm, solvent=old)
    with pytest.raises(NotImplementedError, match='isodensity'):
        iso.fixed_derivatives(dm, solvent=new)
    for key in ('frozen', 'equilibrium_solvation', 'nonelectrostatic', 'radii'):
        trial = moist.Continuum(mol, **new.settings())
        setattr(trial, key, {'frozen': True, 'equilibrium_solvation': False}.get(key, lambda m: 1.))
        with pytest.raises(NotImplementedError):
            nle.fixed_derivatives(dm, solvent=trial)


def test_fixed_radius_guards_and_isolation():
    mf = build(molecule())
    mol, s, dm = mf.mol, mf.with_solvent, mf.make_rdm1()
    original = s.surface
    with pytest.raises(MemoryError):
        nle.fixed_derivatives(dm, solvent=s, max_memory=.001)
    with pytest.raises(ValueError, match='max_memory'):
        nle.fixed_derivatives(dm, solvent=s, max_memory=float('nan'))
    with pytest.raises(NotImplementedError, match='same fixed-radius cavity'):
        nle.fixed_derivatives(dm, solvent=s, load=pressure.Pressure(mol, pv=1.))
    load = pressure.Pressure(mol, pv=1., surface_discretization_method='DROP',
                             vdw_scale=1.35, lebedev_order=11)
    with pytest.raises(ValueError, match='single static surface'):
        nle.fixed_derivatives(dm, solvent=s, load=load)
    assert load.surface is None
    scanner = mf.as_scanner()
    assert scanner.with_solvent is not s and scanner.with_solvent.nle_source == 'mixed'
    x = mol.atom_coords()
    x[1, 2] += .01
    moved = mol.set_geom_(x, unit='Bohr', inplace=False)
    assert abs(scanner(moved)-build(moved).e_tot) < 1.e-9
    assert abs(scanner(mol)-mf.e_tot) < 1.e-9
    assert s.surface is original


def _three_field(s, v, vn):
    """Solve the full trace system directly. Use the expanded source of Eq. 28."""
    op = s.model
    a, n = s.surface['area'], len(v)
    eye = 2.*np.pi*np.eye(n)
    S, W = op.s, op.w
    H, D = eye+W, W-eye
    K, Y = eye-op.outer, op.y
    c, d = 1./s.eps, 1./s.eps_inf
    diff = K-W
    b = -(eye-K+c*diff) @ v-d*(D @ v)-(d-c)*(Y-S) @ (a*vn)
    zero = np.zeros_like(S)
    matrix = np.block([[eye-K, (d-c)*Y, -c*(eye-K)],
                       [H, -S, zero], [zero, S, -D]])
    u, t, psi = np.split(np.linalg.solve(matrix, np.r_[b, np.zeros(2*n)]), 3)
    np.testing.assert_allclose(H @ u, S @ t, atol=1.e-12)
    np.testing.assert_allclose(S @ t, D @ psi, atol=1.e-12)

    # Cross-check Kemmer (2021), Eqs. 3.23–3.24 before combining
    # the first and last rows. Keep the supplied solute derivative
    # on Y-S and use the potential identity only on the Laplace part.
    source = (D+(1.-c)*diff) @ v-d*(D @ v)-(d-c)*(Y-S) @ (a*vn)
    raw = np.block([[eye-K, d*S+(d-c)*(Y-S), (c/d)*diff],
                    [H, -S, zero], [zero, d*S, -D]])
    trace = np.linalg.solve(raw, np.r_[source, np.zeros(2*n)])
    np.testing.assert_allclose(trace, np.r_[u, t, d*psi], atol=1.e-12, rtol=0.)
    return np.linalg.solve(S, u), t


@pytest.mark.parametrize('point', [False, True])
def test_discrete_three_field(point):
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    s = medium(mol, point=point)
    e, _ = s.kernel(dm)
    v, vn = s._fields
    op = s.model
    q, t = _three_field(s, v, vn)
    np.testing.assert_allclose(s.charges(dm), q, atol=1.e-12)
    np.testing.assert_allclose(e, .5*q @ v, atol=1.e-14)
    assert abs(t-(op.w.T @ q+2.*np.pi*q)).max() > 1.e-6

    # Perturb each field independently. Half the surface charge alone
    # is missing the potential source in the reduced energy derivative.
    rng = np.random.default_rng(4865)
    dv, dn = .01*rng.normal(size=(2, len(v)))
    weights = op.weights(v, vn, q)
    assert abs(weights[0]-.5*q).max() > 1.e-6
    response = op.response(v, vn, dv, dn)

    def value(a):
        z, w = v+a*dv, vn+a*dn
        change = op.charges(z, w)
        return np.r_[.5*change @ z, np.concatenate(op.weights(z, w, change))]

    target = np.r_[weights[0] @ dv+weights[1] @ dn, np.concatenate(response)]
    np.testing.assert_allclose((value(.03)-value(-.03))/.06, target, atol=1.e-12)
    np.testing.assert_allclose(weights[0] @ v+weights[1] @ vn, 2.*e, atol=2.e-14)


def test_spherical_charge_and_dipole():
    """Boundary solutions for a central source, with no electronic tail."""
    r, eps, high, length = 3.5, 6., 2., 5.
    x = np.sqrt(eps/high)*r/length
    s = medium(molecule(), eps=eps, high=high, length=length)
    errors = []
    for count in (302, 1202):
        surf = drop.build([[0., 0., 0.]], [r], count)
        op = s._make_model(np, surf)
        diff = []
        for degree, decay in enumerate((1.+x, (x*x+2.*x+2.)/(1.+x))):
            shape = np.ones(count) if degree == 0 else surf['norm_vec'] @ [.6, 0., .8]
            v = shape/r**(degree+1)
            q = op.charges(v, -(degree+1)*v/r)
            a = 1./(eps*(degree+1))+(1./high-1./eps)/decay
            ratio = (a*(degree+1)-1.)/(1.+a*degree)
            diff.append(abs((q @ v)*r**(2*degree+1)/ratio-1.))
        errors.append(np.array(diff))
    assert np.max(errors[1]) < 3.e-3
    assert np.all(errors[1] < .8*errors[0]+5.e-7)


@pytest.mark.parametrize('cavity', ['DROP', 'ISWIG', 'SWIG', 'ISODENSITY'])
@pytest.mark.parametrize('point', [False, True])
def test_joint_variations(cavity, point):
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    rng = np.random.default_rng(648)
    dx, dp = .2*rng.normal(size=(3, 3)), .03*rng.normal(size=dm.shape)
    dm = dm+.2*dp
    _joint_variation(mol, dm, dx, dp, lambda m: medium(m, cavity, point=point))


@pytest.mark.parametrize('scheme', ['DROP', 'ORCA7', 'MOIST2'])
def test_multiple_projections(scheme):
    """Partially open gates and two projections of an SvdW anchor."""
    angle = np.arange(6)*np.pi/3.
    x = 6.05*np.c_[np.cos(angle), np.sin(angle), .1*np.cos(3.*angle)]
    mol = gto.M(atom=[('He', r) for r in x], basis='sto-3g', unit='Bohr', verbose=0)
    rng = np.random.default_rng(530)
    dx = rng.normal(size=x.shape)
    dm = np.diag(np.linspace(1.5, 2., mol.nao))
    dp = .1*rng.normal(size=dm.shape)

    def model(m):
        return moist.Continuum(m, 'NLE', 20., eps_inf=1.9, correlation_length=7.,
                               nle_source='mixed', radii_table=np.full(120, 3.),
                               scheme=scheme, lebedev_order=11)

    ref = _joint_variation(mol, dm, dx/np.linalg.norm(dx), dp, model)
    assert ref['multiple'] > 0


def _joint_variation(mol, dm, dx, dp, model):
    s = model(mol)
    ref = nle.fixed_derivatives(np.stack([.3*dm, .7*dm]), solvent=s)
    assert s.model is None
    assert abs(ref['hessian'].sum(axis=0)).max() < 1.e-8
    assert abs(ref['fock1'].sum(axis=0)).max() < 1.e-8
    target = joint(ref, dx, dp)
    perturbation = np.r_[dx.ravel(), dp.ravel()]

    def sample(t):
        moved = mol.set_geom_(mol.atom_coords()+t*dx, unit='Bohr', inplace=False)
        solvent = model(moved)
        d = dm+t*dp
        e, v = solvent.kernel(d)
        return np.r_[e, solvent.grad(d).ravel(), v.ravel()]

    origin = sample(0.)
    np.testing.assert_allclose(origin, np.r_[ref['energy'], ref['gradient'].ravel(),
                                             ref['fock'].ravel()], atol=1.e-11)
    estimates = []
    for step in (.001, .0005):
        plus, minus = sample(step)-origin, sample(-step)-origin
        slope = (plus-minus)/(2.*step)
        estimates.append(np.r_[slope, (plus[0]+minus[0])/step**2])
    exact = np.r_[origin[1:] @ perturbation, target, target @ perturbation]
    np.testing.assert_allclose((4.*estimates[1]-estimates[0])/3., exact, atol=3.e-8, rtol=0.)
    if not s.follows_density:
        _, f = s.kernel(dm)
        batch = np.stack([dp, dm, dp.T])
        np.testing.assert_allclose(ref['response'](batch), s._B_dot_x(batch), atol=1.e-10)
        # The nuclear potential is fixed, so the reaction matrix is
        # affine in the electronic density on a static surface.
        _, nuclear = s.kernel(np.zeros_like(dm))
        np.testing.assert_allclose(ref['response'](dm), f-nuclear, atol=1.e-10)
    return ref


def test_local_limit_and_vacuum():
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    local = moist.Continuum(mol, 'IEF-PCM', 6., cavity='ISODENSITY', lebedev_order=11)
    expected = iso.fixed_derivatives(dm, solvent=local)
    for eps, high, length in ((6., 6., 2.), (6., 6., 25.), (1., 1., 3.), (6., 2., 1.e9)):
        s = medium(mol, 'ISODENSITY', eps=eps, high=high, length=length)
        fixed = nle.fixed_derivatives(dm, solvent=s)
        if length > 1.e8:
            fast = moist.Continuum(mol, 'IEF-PCM', high, cavity='ISODENSITY', lebedev_order=11)
            expected = iso.fixed_derivatives(dm, solvent=fast)
        for key in ('energy', 'gradient', 'fock', 'hessian', 'fock1', 'density_kernel'):
            np.testing.assert_allclose(fixed[key], 0. if eps == 1. else expected[key],
                                       rtol=0., atol=1.e-7 if length > 1.e8 else 5.e-11)


@pytest.mark.parametrize('spin,options,steps', [
    (0, dict(cavity='DROP'), (.004, .002)),
    (0, dict(cavity='ISWIG', fit=True, point=True), (.0004, .0002)),
    (0, dict(cavity='SWIG', xc='pbe0'), (.002, .001)),
    (1, dict(cavity='DROP', fit=True, xc='pbe', point=True, mix=True), (.0005, .00025)),
    (0, dict(cavity='ISODENSITY', scheme='MOIST2', xc='tpss'), (.004, .002)),
    (1, dict(cavity='ISODENSITY', fit=True, point=True), (.004, .002)),
])
def test_equilibrium(spin, options, steps):
    result = probe(molecule(spin), options, steps=steps, angular=False)
    assert result['response_residual'] < 1.e-9
    assert result['gradient_check'] < 1.e-8
    assert result['translation'] < 1.e-7
    assert result['dipole_translation'] < 1.e-7
    assert not result['changes']
    for sample in result['direction']:
        assert sample['energy1'] < 1.e-7
        assert sample['energy2'] < 5.e-6
        assert sample['gradient1'] < 1.e-6
        assert sample['dipole1'] < 4.e-6


@pytest.mark.parametrize('cavity', ['DROP', 'ISODENSITY'])
def test_driver_and_pressure(cavity):
    mf = build(molecule(), cavity=cavity, mix=True)
    s, p = mf.with_solvent, mf.with_pressure
    refs = s.surface, p.surface
    out = nle.analyze(mf)
    h = out['hessian']
    driver = mf.Hessian()
    assert out['stencil_evaluations'] == 0 and isinstance(h, np.ndarray)
    driver.level_shift = .2
    subset = [2, 0]
    block = driver.kernel(atmlst=subset)
    np.testing.assert_allclose(h[np.ix_(subset, subset)], block, atol=1.e-9)
    np.testing.assert_allclose(out['dipole_derivative'][subset], driver.dipole_derivative,
                               atol=1.e-9)
    assert refs[0] is s.surface and refs[1] is p.surface
    if cavity == 'ISODENSITY':
        np.testing.assert_allclose(iso.kernel(mf), h, atol=1.e-10)
    else:
        dm = mf.make_rdm1()
        v = out['fixed']['response'](dm)
        np.testing.assert_allclose(v, s._B_dot_x(dm)+p.response(dm, dm), atol=1.e-10)
    s.correlation_length *= 2.
    with pytest.raises(ValueError, match='stale'):
        driver.kernel()
    assert driver.de is None


def test_equilibrium_stencil_and_surface_changes():
    mf = build(molecule(), point=True)
    result = nle.vibrational(mf)
    check = nle.analyze(mf, method='gradient', order=4, step=.001)
    assert check['stencil_evaluations'] == 36
    assert check['minimum_overlap'] > .999
    np.testing.assert_allclose(check['hessian'], result['hessian'], atol=1.e-6)
    np.testing.assert_allclose(check['dipole_derivative'], result['dipole_derivative'], atol=2.e-6)
    wet = build(molecule(), cavity='ISWIG')
    with pytest.raises(ValueError, match='active sphere points'):
        nle.analyze(wet, method='gradient', step=.002)


@pytest.mark.parametrize('cavity', ['DROP', 'ISODENSITY'])
def test_hydrogen_fluoride(cavity):
    out = stretch(dict(cavity=cavity, tolerance=1.e-10), build=build, driver=nle, strict=True)
    assert out['max_gradient'] < 1.e-7
    assert out['frequency'] > 0. and out['ir'] > 0.
    for step in ('0.004', '0.002'):
        check = out[step]
        assert check['residual'] < .002
        assert check['ir_residual'] < .001


def test_static_response_and_newton():
    mol = molecule()
    direct = build(mol)
    s = direct.with_solvent
    alternative = moist.attach(scf.RHF(mol), **s.settings()).newton().run(conv_tol=1.e-11)
    assert alternative.converged and abs(direct.e_tot-alternative.e_tot) < 1.e-9
    d = np.random.default_rng(22).normal(size=(3, mol.nao, mol.nao))
    base = direct.undo_solvent()
    for spin in (True, False):
        explicit = base.gen_response(singlet=spin)(d)
        if spin:
            explicit += s._B_dot_x(d)
        np.testing.assert_allclose(direct.gen_response(singlet=spin)(d), explicit, atol=1.e-10)


@pytest.mark.parametrize('key', ['na_nonlocal', 'water_nonlocal'])
def test_stored_orca_controls(key):
    """No ORCA executable needed. These original inputs used the optical default."""
    data = json.loads(DATA.read_text())
    case = data['cases'][key]
    mol = gto.M(atom=case['atoms'], basis=data['basis'], charge=case['charge'], verbose=0)
    name, eps, opts, _ = model(case)
    s = moist.attach(scf.RHF(mol), name, eps, nle_source='mixed', lebedev_order=17,
                     cavity=case['cavity'], scheme='ORCA7', **opts)
    s.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    assert s.converged
    assert abs(s.e_tot-case['energy']) < 5.e-9
    grad = s.nuc_grad_method().kernel()
    np.testing.assert_allclose(grad.ravel(), case['gradient'], atol=2.e-7, rtol=0.)
    result = nle.analyze(s)
    assert result['translation'] < 1.e-7
    assert result['dipole_translation'] < 1.e-7
