"""Fixed-radius MOIST. Independent joint, relaxed and SCF driver checks."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.isodensity_hessian import MODELS, PARAMS, stretch
from benchmarks.moist_hessian import RADICAL, WATER, build, probe
from electrolites import moist, moist_hessian as hess, pressure
from test_isodensity_surface import joint


def molecule(spin=0):
    return gto.M(atom=RADICAL if spin else WATER, spin=spin, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('model,cavity,point', [
    ('cpcm', 'ISWIG', True), ('cosmo', 'DROP', False),
    ('iefpcm', 'DROP', False), ('ssvpe', 'SWIG', False),
    ('dpcm', 'ISWIG', False), ('dpcm', 'DROP', True),
    ('slic', 'DROP', False), ('slic', 'SWIG', True),
    ('lpb', 'DROP', False), ('nle', 'ISWIG', True),
])
def test_joint_derivatives(model, cavity, point):
    """Nonstationary AO density and simultaneous geometry and orbital variations."""
    mol = molecule()
    rng = np.random.default_rng(885)
    dm = scf.RHF(mol).run().make_rdm1()
    dx = rng.normal(size=(3, 3))*.2
    dp = rng.normal(size=dm.shape)*.03
    dp += dp.T

    def medium(m):
        return moist.Continuum(m, MODELS[model], 20., cavity=cavity, lebedev_order=11,
                               point_potential=point, **PARAMS.get(model, {}))

    s = medium(mol)
    out = hess.fixed_derivatives(np.stack((.6*dm, .4*dm)), solvent=s)
    assert s.model is None and 'density_kernel' not in out
    dense = hess.fixed_derivatives(dm, solvent=s, dense=True)
    for key in ('hessian', 'fock1'):
        np.testing.assert_allclose(out[key], dense[key], atol=1.e-10, rtol=0.)
    assert out['fixed_asymmetry'] < 1.e-8
    assert abs(out['fock1'].sum(axis=0)).max() < 1.e-8
    s.kernel(dm)
    batch = np.stack((dp, dm-dp, dm))
    np.testing.assert_allclose(out['response'](batch), s._B_dot_x(batch), atol=1.e-10)
    np.testing.assert_allclose(out['response'](batch), dense['response'](batch), atol=1.e-10)
    target = joint(out, dx, dp)
    direction = np.r_[dx.ravel(), dp.ravel()]

    def sample(t):
        shifted = mol.set_geom_(mol.atom_coords()+t*dx, unit='Bohr', inplace=False)
        p = dm+t*dp
        other = medium(shifted)
        energy, v = other.kernel(p)
        return np.r_[energy, other.grad(p).ravel(), v.ravel()]

    zero = sample(0.)
    np.testing.assert_allclose(zero, np.r_[out['energy'], out['gradient'].ravel(),
                                            out['fock'].ravel()], atol=1.e-11)
    steps = []
    for delta in (.001, .0005):
        up, down = sample(delta)-zero, sample(-delta)-zero
        steps.append(np.r_[(up-down)/(2.*delta), (up[0]+down[0])/delta**2])
    exact = np.r_[zero[1:] @ direction, target, target @ direction]
    np.testing.assert_allclose((4.*steps[1]-steps[0])/3., exact, atol=5.e-8, rtol=0.)


@pytest.mark.parametrize('spin,options,step', [
    (0, dict(model='iefpcm', scheme='ORCA7'), .002),
    (0, dict(model='ssvpe', cavity='SWIG', point=True, xc='pbe0'), .001),
    (0, dict(model='dpcm', cavity='ISWIG', fit=True), .0002),
    (1, dict(model='slic', point=True, fit=True, xc='pbe'), .0005),
    (1, dict(model='lpb', cavity='SWIG'), .001),
    (0, dict(model='nle', scheme='MOIST2'), .002),
    (0, dict(model='mix', point=True), .0005),
])
def test_relaxed(spin, options, step):
    out = probe(molecule(spin), options, steps=(step*2., step), angular=False)
    assert out['response_residual'] < 1.e-9
    assert out['gradient_check'] < 1.e-8
    assert out['translation'] < 1.e-7
    assert out['dipole_translation'] < 1.e-7
    assert not out['changes']
    for sample in out['direction']:
        assert sample['energy1'] < 2.e-7
        assert sample['energy2'] < 5.e-6
        assert sample['gradient1'] < 2.e-6
        assert sample['dipole1'] < 4.e-6


@pytest.mark.parametrize('kw', [dict(model='dpcm', point=True), dict(model='mix'),
                                dict(model='nle')])
def test_driver_and_isolation(kw):
    mf = build(molecule(), **kw)
    s = mf.with_solvent
    fields = s.surface, s._matrix, s._fields, mf.mo_coeff, mf.chkfile
    out = hess.analyze(mf)
    assert out['stencil_evaluations'] == 0
    driver = mf.Hessian()
    assert isinstance(driver, hess.Hessian)
    driver.level_shift = .2
    selected = [2, 0]
    part = driver.kernel(atmlst=selected)
    np.testing.assert_allclose(part, out['hessian'][np.ix_(selected, selected)], atol=1.e-9)
    np.testing.assert_allclose(driver.dipole_derivative, out['dipole_derivative'][selected],
                               atol=1.e-9)
    assert all(a is b for a, b in zip(fields, (s.surface, s._matrix, s._fields,
                                              mf.mo_coeff, mf.chkfile)))
    s.eps = 3.
    with pytest.raises(ValueError, match='stale'):
        driver.kernel()
    assert driver.de is None and driver.dipole_derivative is None


def test_dielectric_limits():
    mol = molecule()
    vacuum = scf.RHF(mol).run(conv_tol=1.e-13)
    dry = build(mol, model='ssvpe', eps=1.)
    np.testing.assert_allclose(hess.kernel(dry), vacuum.Hessian().kernel(), atol=1.e-7)
    dm = vacuum.make_rdm1()
    high = [hess.fixed_derivatives(dm, solvent=moist.Continuum(mol, name, np.inf,
                                                              lebedev_order=7))
            for name in ('COSMO', 'C-PCM')]
    for key in ('hessian', 'fock1'):
        np.testing.assert_allclose(high[0][key], high[1][key], atol=1.e-11)


def test_low_memory_action():
    mol = gto.M(atom='H 0 0 0; H 0 .1 .8', basis='cc-pvtz', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    s = moist.Continuum(mol, 'IEFPCM', cavity='ISWIG', lebedev_order=5)
    with pytest.raises(MemoryError, match='packed'):
        hess.fixed_derivatives(dm, solvent=s, max_memory=5., dense=True)
    out = hess.fixed_derivatives(dm, solvent=s, max_memory=5.)
    assert 'density_kernel' not in out
    s.kernel(dm)
    np.testing.assert_allclose(out['response'](dm), s._B_dot_x(dm), atol=1.e-10)
    with pytest.raises(ValueError, match='total AO'):
        out['response'](np.eye(2))
    with pytest.raises(NotImplementedError, match='real'):
        out['response'](dm+0.j)


@pytest.mark.parametrize('mixed', [False, True])
def test_pressure_and_nonelectrostatic_response(mixed):
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    opts = dict(method='NLE', eps_inf=2., correlation_length=5., nle_source='mixed') if mixed else {}
    s = moist.Continuum(mol, **opts, nonelectrostatic='water', lebedev_order=11)
    load = pressure.Pressure(mol, gostshyp=10., pv=1., surface_discretization_method='DROP',
                             lebedev_order=11)
    ref = hess.fixed_derivatives(dm, solvent=s, load=load, dense=True)
    out = hess.fixed_derivatives(dm, solvent=s, load=load)
    for key in ('gradient', 'hessian', 'fock1', 'surface_curvature'):
        np.testing.assert_allclose(out[key], ref[key], atol=1.e-10, rtol=0.)
    d = np.random.default_rng(12).normal(size=(2, 3, mol.nao, mol.nao))
    np.testing.assert_allclose(out['response'](d), ref['response'](d), atol=1.e-10)
    assert load.surface is None and s.model is None


def test_stationary_stretch():
    out = stretch(dict(model='slic', tolerance=1.e-10), build=build, driver=hess, strict=True)
    assert out['max_gradient'] < 1.e-7
    assert out['frequency'] > 0. and out['ir'] > 0.
    for step in ('0.004', '0.002'):
        assert out[step]['residual'] < .002
        assert out[step]['ir_residual'] < .001


def test_stencil():
    mf = build(molecule(), model='dpcm')
    ref = hess.analyze(mf)
    fd = hess.analyze(mf, method='gradient', order=4, step=.001)
    assert fd['stencil_evaluations'] == 36 and fd['minimum_overlap'] > .999
    np.testing.assert_allclose(fd['hessian'], ref['hessian'], atol=1.e-6)
    np.testing.assert_allclose(fd['dipole_derivative'], ref['dipole_derivative'], atol=2.e-6)
    with pytest.raises(ValueError, match='active sphere points'):
        hess.analyze(build(molecule(), cavity='ISWIG'), method='gradient', step=.002)


def test_boundaries():
    mol = molecule()
    for ref in (scf.RHF(mol), scf.RHF(mol).PCM(), moist.attach(scf.RHF(mol), cavity='ISODENSITY'),
                pressure.attach(scf.RHF(mol), pv=1.)):
        with pytest.raises(NotImplementedError, match='fixed radii'):
            hess.analyze(ref)
    mf = moist.attach(scf.RHF(mol))
    assert isinstance(mf.Hessian(), hess.Hessian)
    with pytest.raises(ValueError, match='converge'):
        mf.Hessian().kernel()
    for key, value in [('frozen', True), ('equilibrium_solvation', False),
                       ('nonelectrostatic', lambda m: {})]:
        obj = moist.attach(scf.RHF(mol))
        setattr(obj.with_solvent, key, value)
        with pytest.raises(NotImplementedError, match='equilibrium'):
            obj.Hessian()
    for ref in (scf.ROHF(molecule(1)), dft.ROKS(molecule(1))):
        with pytest.raises(NotImplementedError, match='RHF'):
            moist.attach(ref).Hessian()
    with pytest.raises(MemoryError, match='memory'):
        hess.fixed_derivatives(np.eye(mol.nao), solvent=mf.with_solvent, max_memory=.001)


@pytest.mark.parametrize('name,cavity', [
    ('C-PCM', 'ISWIG'), ('COSMO', 'SWIG'), ('IEF-PCM', 'ISWIG'), ('SS(V)PE', 'SWIG'),
])
def test_independent_pcm_hessian(name, cavity):
    """Compare analytic fixed and total derivatives to PySCF on identical spheres."""
    from pyscf.solvent.hessian.pcm import analytical_grad_vmat
    mol = gto.M(atom='H .1 -.1 .05; F .2 .2 1', basis='sto-3g', verbose=0)
    ref = scf.RHF(mol).PCM()
    s = ref.with_solvent
    s.method, s.eps, s.surface_discretization_method, s.lebedev_order = name, 20., cavity, 7
    s.equilibrium_solvation = True
    mf = moist.attach(scf.RHF(mol), name, 20., cavity=cavity, lebedev_order=7)
    for obj in (ref, mf):
        obj.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        assert obj.converged
    assert abs(ref.e_tot-mf.e_tot) < 1.e-10
    dm = ref.make_rdm1()
    out = hess.fixed_derivatives(dm, solvent=mf.with_solvent)
    np.testing.assert_allclose(out['fock1'], analytical_grad_vmat(s, dm), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(out['hessian'], s.hess(dm), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(mf.Hessian().kernel(), ref.Hessian().kernel(), atol=1.e-8, rtol=0.)


def test_charged_slic_static_potential():
    """A constant interface potential shifts a charged solute by Q phi."""
    mol = gto.M(atom='O 0 0 .2; H .3 .8 -.3; H -.92 .03 -.3; H .5 -.75 -.3',
                charge=1, basis='sto-3g', verbose=0)
    options = dict(method='SLIC', eps=20., slic=moist.SLIC_WATER, lebedev_order=7)
    mf = moist.attach(scf.RHF(mol), phi_static=.07, **options)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    result = hess.analyze(mf)
    assert result['translation'] < 1.e-8
    np.testing.assert_allclose(result['dipole_derivative'].sum(axis=0),
                               mol.charge*np.eye(3), atol=1.e-8, rtol=0.)
    base = hess.fixed_derivatives(mf.make_rdm1(), solvent=moist.Continuum(mol, **options))
    medium = result['fixed']
    assert medium['energy']-base['energy'] == pytest.approx(mol.charge*.07, abs=1.e-13)
    for key in ('fock', 'gradient', 'fock1', 'hessian'):
        np.testing.assert_allclose(medium[key], base[key], atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('cavity', ['ISODENSITY', 'DROP', 'ISWIG'])
def test_solvent_hess(cavity):
    """The PCM-style call holds the AO density fixed and includes no SCF terms."""
    from electrolites import isodensity_hessian as iso
    from electrolites._equilibrium_hessian import _differentiate

    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    blocks = np.stack((.4*dm, .6*dm))
    s = moist.Continuum(mol, 'IEF-PCM', 20., cavity=cavity, lebedev_order=7)
    actual = s.hess(blocks)
    assert s.model is None and actual.shape == (3, 3, 3, 3)
    driver = iso if s.follows_density else hess
    expected = driver.fixed_derivatives(dm, solvent=s)['hessian']
    np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=0.)

    def gradient(m, *args):
        obj = moist.Continuum(m, **s.settings())
        obj.kernel(dm)
        return obj.grad(dm)

    numerical = _differentiate(mol, gradient, .0001, 2).reshape(3, 3, 3, 3)
    np.testing.assert_allclose(actual, numerical.transpose(0, 2, 1, 3), atol=2.e-6, rtol=0.)
    s.frozen = True
    with pytest.raises(NotImplementedError, match='equilibrium'):
        s.hess(dm)
    s.radii = np.ones(mol.natm)
    with pytest.raises(NotImplementedError, match='per-atom radii'):
        s.hess(dm)
