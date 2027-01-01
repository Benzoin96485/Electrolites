"""Independent checks of the CFC level set, its pullback and nuclear jets."""
import math

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.isodensity_orca import WATER, _direction
from electrolites import drop, moist, moist_electric, pressure
from test_moist_electric import centered, displaced


def molecule():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


def moved(m, delta):
    return m.set_geom_(m.atom_coords()+delta, unit='Bohr', inplace=False)


def fourth(f, h):
    return (8.*(f(h)-f(-h))-f(2.*h)+f(-2.*h))/(12.*h)


def scalar(point, centers, radii, a1, a2, c):
    u = (point-centers)/radii[:, None]
    s = [math.hypot(*row) for row in u]
    pd = sum(math.exp(a1*(x-1.)) for x in s)
    for i in range(len(s)):
        for j in range(i):
            t = 1.-sum(x*y for x, y in zip(u[i], u[j]))
            pd += c*t**4*math.exp(a2*(s[i]+s[j]-2.))
    return -math.log(pd)


@pytest.mark.parametrize('params', [(-15., -9., 5.), (-12., -8., 3.), (-20., -5., .2)])
def test_spatial_and_adjoint(monkeypatch, params):
    centers = np.array([[0., 0., 0.], [1., -2., 1.], [-.5, .1, 1.], [3., 1., 1.]])
    radii = np.array([1., 2., 1.3, 2.5])
    level = drop.CFC(centers, radii, *params)
    rng = np.random.default_rng(5736)
    xyz = 2.*rng.normal(size=(16, 3))
    xyz[0] = [0., 0., 2.]  # T_01 = 0 exactly. No division by the polynomial.
    s, g, h = level.jet(xyz)
    reference = [scalar(p, centers, radii, *params) for p in xyz]
    np.testing.assert_allclose(s, reference, atol=2.e-14)
    np.testing.assert_allclose(level.value(xyz), reference, atol=2.e-14)
    for axis in np.eye(3):
        dg = fourth(lambda t: level.jet(xyz+t*axis)[1], 2.e-5)
        ds = fourth(lambda t: level.value(xyz+t*axis), 2.e-5)
        np.testing.assert_allclose(dg, h @ axis, atol=2.e-8, rtol=1.e-9)
        np.testing.assert_allclose(ds, g @ axis, atol=2.e-9, rtol=1.e-9)

    weights = [rng.normal(size=v.shape) for v in (s, g, h)]
    da, dx, dr = level.contract(xyz, *weights)
    np.testing.assert_allclose(da.sum(axis=0)+dx.sum(axis=0), 0., atol=1.e-11)
    for component, grad in enumerate((da, dx, dr)):
        delta = [np.zeros_like(v) for v in (da, dx, dr)]
        delta[component] = rng.normal(size=grad.shape)
        a, x, b = delta

        def objective(t):
            model = drop.CFC(centers+t*a, radii+t*b, *params)
            return sum(np.vdot(w, v) for w, v in zip(weights, model.jet(xyz+t*x)))

        slope = fourth(objective, 1.e-5)
        np.testing.assert_allclose(np.vdot(delta[component], grad), slope,
                                   rtol=3.e-9, atol=3.e-8)
    monkeypatch.setattr(drop, 'BLOCK', 300)
    for expected, actual in zip((da, dx, dr), level.contract(xyz, *weights)):
        np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=1.e-12)


def test_isolated_atom_and_remote_limit():
    level = drop.CFC([[.1, .2, .3]], [3.])
    x = np.array([[1.e3, 0., 0.], [1., 2., 3.]])
    s, g, h = level.jet(x)
    d = x-level.centers
    rho = np.linalg.norm(d, axis=1)
    e = d/rho[:, None]
    np.testing.assert_allclose(s, 5.*rho-15., atol=1.e-12)
    np.testing.assert_allclose(g, 5.*e, atol=1.e-14)
    np.testing.assert_allclose(h, 5.*(np.eye(3)-e[:, :, None]*e[:, None])/rho[:, None, None],
                               atol=2.e-14)
    assert level.value(level.centers)[0] == -15.
    with pytest.raises(ValueError, match='singular'):
        level.jet(level.centers)
    remote = drop.CFC([[0., 0., 0.], [1., 0., 0.]], [1., 1.], a1=-1.e-6)
    with pytest.raises(MemoryError, match='CFC seed lattice'):
        drop._lattice(remote, .4)
    atom = gto.M(atom='He .1 .2 .3', unit='Bohr', verbose=0)
    load = pressure.Pressure(atom, surface_discretization_method='CFC-DROP',
                             radii_table=np.full(120, 3.), lebedev_order=11)
    assert abs(load.volume()-36.*np.pi) < 1.e-12
    assert np.max(abs(load.volume_hessian())) < 1.e-12


@pytest.mark.parametrize('options', [dict(), dict(cfc=dict(a1=-12., c=3.5)),
                                    dict(cfc=(-15., -7., 9.), wleb_prune=0, drop_tolerance=1.e-13)])
def test_surface_pullback(options):
    mol = molecule()
    coords = mol.atom_coords()
    radii = 1.2*drop.modified_Bondi[mol.atom_charges()]
    rng = np.random.default_rng(302)
    du = rng.normal(size=radii.shape)
    dx = _direction()

    def at(t):
        return drop.for_molecule(moved(mol, t*dx), 110, method='CFC-DROP',
                                 radii=radii+t*du, **options)

    s = at(0.)
    assert np.max(abs(s._level.value(s['grid_coords']))) < 1.e-11
    fields = dict(coords='grid_coords', normals='norm_vec', area='area', switch='switch_fun',
                  exponent='charge_exp', curvature='mean_curvature')
    weights = {key: rng.normal(size=s[v].shape) for key, v in fields.items()}
    da, dr = s.adjoint(**weights)

    def value(t):
        surf = at(t)
        np.testing.assert_array_equal(surf['anchor'], s['anchor'])
        return sum(np.vdot(weights[k], surf[v]) for k, v in fields.items())

    reference = fourth(value, 2.e-5)
    assert abs(reference-(np.vdot(dx, da)+du @ dr)) < 2.e-7
    np.testing.assert_allclose(da.sum(axis=0), weights['coords'].sum(axis=0), atol=2.e-10)
    s._state['pruning_info']['projection_margin'] = 1.e-8
    with pytest.raises(ValueError, match='hard cutoff'):
        s.volume_gradient()


@pytest.mark.parametrize('bad', [dict(a1=0.), dict(a2=0.), dict(a1=1.), dict(c=-1.), dict(c=0.),
                                 dict(a1=np.inf), dict(a2=np.nan), dict(c=True), dict(m=4),
                                 dict(c='2'), (-15., -9.), 1.])
def test_reject_invalid_parameters(bad):
    mol = molecule()
    with pytest.raises(ValueError, match='CFC'):
        moist.Continuum(mol, cavity='CFC-DROP', cfc=bad)
    with pytest.raises(ValueError, match='CFC'):
        pressure.Pressure(mol, surface_discretization_method='CFC-DROP', cfc=bad)


def test_copy_and_incompatible_controls():
    mol = molecule()
    cfg = dict(cavity='cfc', cfc=dict(a2=-8.), lebedev_order=17)
    wet = moist.attach(scf.RHF(mol), **cfg)
    config = wet.with_solvent.settings()
    assert config['cavity'] == 'CFC-DROP' and config['cfc'] == (-15., -8., 5.)
    assert config['wleb_prune'] == 2 and config['scheme'] == 'ORCA7'
    assert config == moist.Continuum(mol, **config).settings()
    equal = pressure.attach(wet, pv=3., cfc={'a2': -8.}, surface_discretization_method='CFC')
    assert equal.with_pressure.cfc == config['cfc']
    pair = pressure.attach(wet, pv=3.)
    load = pair.with_pressure
    assert load.cfc == config['cfc']
    load.build()
    wet.with_solvent.build()
    np.testing.assert_array_equal(load.surface['area'], wet.with_solvent.surface['area'])
    load.cfc = (-12., -9., 3.)
    with pytest.raises(ValueError, match='stale'):
        load.volume_hessian()
    with pytest.raises(ValueError, match='share'):
        pressure.attach(wet, cfc=(-14., -8., 5.), pv=3.)
    with pytest.raises(ValueError, match='CFC'):
        moist.Continuum(mol, cfc={})
    with pytest.raises(ValueError, match='blend'):
        drop.for_molecule(mol, method='CFC-DROP', blend=(5., 1., 0., 0.))
    with pytest.raises(ValueError, match='ISWIG'):
        pressure.Pressure(mol, surface_discretization_method='CFC-DROP', cut_f=.01)
    with pytest.raises(ValueError, match='radii'):
        moist.Continuum(mol, **cfg, radii=np.ones(3))
    with pytest.raises(ValueError, match='wleb_prune'):
        drop.for_molecule(mol, method='CFC-DROP', scheme='MOIST2', wleb_prune=0)


def test_field_response():
    mf = moist.attach(scf.RHF(molecule()), 'IEF-PCM', cavity='CFC-DROP', cfc=dict(a2=-7.),
                      point_potential=True, lebedev_order=11)
    mf = pressure.attach(mf, gostshyp=3., pv=1.).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    out = moist_electric.analyze(mf)
    u = np.array([.3, -.4, .5])
    first, second = centered(lambda t: displaced(mf, t*u).dip_moment(unit='AU', verbose=0), .004)
    np.testing.assert_allclose(first, out['polarizability'] @ u, atol=2.e-7, rtol=0.)
    ref = np.einsum('ijk,j,k->i', out['hyperpolarizability'], u, u)
    np.testing.assert_allclose(second, ref, atol=1.e-4, rtol=0.)


@pytest.mark.parametrize('split', [False, True])
def test_regular_projection_hessian(split):
    # The standard coupling has partially open gates. A smaller pair
    # contribution allows two regular projections of several anchors.
    angle = np.arange(6)*np.pi/3
    x = 6.05*np.c_[np.cos(angle), np.sin(angle), .1*np.cos(3.*angle)]
    mol = gto.M(atom=[('He', row) for row in x], unit='Bohr', verbose=0)
    opts = dict(lebedev_order=11, surface_discretization_method='CFC-DROP',
                radii_table=np.full(120, 3.))
    if split:
        opts.update(wleb_prune=0, cfc=(-16.5, -9., .001))
    load = pressure.Pressure(mol, **opts).build()
    surface = load.surface
    if split:
        assert len(surface['anchor']) > len(np.unique(surface['anchor']))
    else:
        gate = surface._state['gate']
        assert np.any((gate > 0.) & (gate < 1.))
    h = load.volume_hessian()
    np.testing.assert_allclose(h.sum(axis=0), 0., atol=3.e-9)
    np.testing.assert_allclose(h, h.transpose(1, 0, 3, 2), atol=3.e-9)
    d = np.random.default_rng(37).normal(size=x.shape)
    d /= np.linalg.norm(d)
    hd = np.einsum('abxy,by->ax', h, d)

    def grad(t):
        other = pressure.Pressure(moved(mol, t*d), **opts).build()
        np.testing.assert_array_equal(other.surface['anchor'], surface['anchor'])
        return other.surface.volume_gradient()

    np.testing.assert_allclose(hd, fourth(grad, 2.e-5), atol=1.e-6, rtol=2.e-8)


def test_projection_hessian_guards():
    load = pressure.Pressure(molecule(), surface_discretization_method='CFC-DROP',
                             lebedev_order=11).build()
    load.surface._state['branches']['lam'][0] += .01
    with pytest.raises(ValueError, match='unconverged DROP'):
        load.volume_hessian()
    load.build()
    load.max_memory = .1
    with pytest.raises(MemoryError, match='DROP'):
        load.volume_hessian()


@pytest.mark.parametrize('method,keywords', [
    ('C-PCM', {}), ('COSMO', {}), ('IEF-PCM', {}), ('SS(V)PE', {}),
    ('DPCM', {}), ('LPB', dict(kappa=.17)),
    ('SLIC', dict(slic=moist.SLIC_WATER)), ('NLE', dict(eps_inf=1.7, correlation_length=15.))])
def test_joint_hessian_and_operator(method, keywords):
    """Differentiate all first derivatives in a mixed geometry/density direction."""
    from electrolites import moist_hessian
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()
    dx = _direction()
    rng = np.random.default_rng(1271)
    delta = rng.normal(size=dm.shape)
    dp = .02*(delta+delta.T)

    def continuum(t):
        return moist.Continuum(moved(mol, t*dx), method, cavity='CFC-DROP', cfc=dict(c=4.5),
                               lebedev_order=11, point_potential=method != 'SS(V)PE', **keywords)

    sol = continuum(0.)
    response = moist_hessian.fixed_derivatives(dm, solvent=sol)
    full = moist_hessian.fixed_derivatives(dm, solvent=sol, dense=True)
    for key in ('hessian', 'fock1'):
        np.testing.assert_allclose(response[key], full[key], atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(response['response'](dp), full['response'](dp), atol=1.e-10)
    dg = np.einsum('abxy,by->ax', response['hessian'], dx)
    dg += np.einsum('axij,ij->ax', response['fock1'], dp)
    dv = np.einsum('axij,ax->ij', response['fock1'], dx)+response['response'](dp)
    energy = np.vdot(response['gradient'], dx)+np.vdot(response['fock'], dp)
    sol.kernel(dm)

    def sample(t):
        obj = continuum(t)
        e, v = obj.kernel(dm+t*dp)
        np.testing.assert_array_equal(obj.surface['anchor'], sol.surface['anchor'])
        return np.r_[e, obj.grad(dm+t*dp).ravel(), v.ravel()]

    np.testing.assert_allclose(fourth(sample, 5.e-5), np.r_[energy, dg.ravel(), dv.ravel()],
                               atol=2.e-8, rtol=0.)


def test_raman_response():
    mol, direction = molecule(), _direction()

    def run(t):
        obj = moist.attach(scf.RHF(moved(mol, t*direction)), 'IEF-PCM', cavity='CFC-DROP',
                           point_potential=True, lebedev_order=11)
        obj.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        assert obj.converged
        return obj

    out = moist_electric.raman_response(run(0.))
    assert out['stencil_evaluations'] == 0 and out['translation'] < 1.e-8
    target = np.einsum('axij,ax->ij', out['derivative'], direction)
    ref = fourth(lambda t: moist_electric.polarizability(run(t)), .0002)
    np.testing.assert_allclose(target, ref, atol=2.e-6, rtol=0.)
