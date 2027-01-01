"""Independent derivatives and screening tests for the ORCA 7 angular grid."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import gen_grid

from electrolites import drop, isodensity, isodensity_hessian, moist, pressure


WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
CONFIG = dict(scheme='ORCA7', wleb_prune=5)


def _molecule():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('level', range(6))
def test_angular_mask(level):
    # Projecting the reference sphere onto itself leaves the angular
    # quadrature invariant, regardless of radius, including near pruning.
    unit = gen_grid.MakeAngularGrid(974)
    w = 4.*np.pi*unit[:, 3]
    low = 10.**(2*level-14) if level else 5.e-12
    x = (w-low)/(99.*low)
    keep = (x > 0.) & (x < 1.)
    t = x[keep]
    effective = w.copy()
    effective[keep] /= 1.+np.exp(1./t**2-1./(1.-t)**2)
    if level == 5:
        assert (abs(effective-w) > 1.e-6).any()
    for radius in (1.5, 3.):
        s = drop.build([[0., 0., 0.]], [radius], 974, scheme='ORCA7', wleb_prune=level)
        mask = effective > low
        assert np.array_equal(s['anchor'], np.flatnonzero(mask))
        np.testing.assert_allclose(s['area'], effective[mask]*radius**2, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(s['charge_exp'], drop.XI[974]/(radius*np.sqrt(effective[mask])))
        assert s.pruning_info['points'] == mask.sum()


def test_density_derivatives_on_active_weight():
    # Spherical normalized one-primitive density.  The unpruned angular
    # projection scales as r(n)^2 / R^2, independently of the surface solver.
    a, rho, n = .8, 1.e-3, 2.
    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [a, 1.]]]}, verbose=0)
    weights = 4.*np.pi*gen_grid.MakeAngularGrid(590)[:, 3]

    def radius2(pop):
        return np.log(pop*(2.*a/np.pi)**1.5/rho)/(2.*a)

    anchor = np.sqrt(radius2(n)*weights.min()/.00505)

    def volume(pop):
        r2 = radius2(pop)
        w = weights*r2/anchor**2
        t = (w-.0001)/.0099
        inside = (t > 0.) & (t < 1.)
        u = t[inside]
        w[inside] /= 1.+np.exp(1./u**2-1./(1.-u)**2)
        return np.sqrt(r2)*anchor**2*w[w > .0001].sum()/3.

    s = isodensity.build(mol, np.array([[n]]), [anchor], points=590, rho0=rho, **CONFIG)
    assert np.max(s._state['area_slope']) > 5.
    response = isodensity_hessian.volume_derivatives(s)
    step = np.longdouble('.0005')
    mm, m, mid, p, pp = [volume(n+i*step) for i in range(-2, 3)]
    first = (mm-8.*m+8.*p-pp)/(12.*step)
    second = (-mm+16.*m-30.*mid+16.*p-pp)/(12.*step**2)
    assert abs(response['volume']-mid) < 1.e-10
    assert abs(response['fock'][0, 0]-first) < 2.e-9
    assert abs(s.response(**s.volume_terms())[0, 0]-first) < 2.e-9
    assert abs(response['response'](np.ones((1, 1)))[0, 0]-second) < 2.e-7


def test_geometry_and_radii_on_active_weight():
    mol = _molecule()
    xyz = mol.atom_coords()
    radii = drop.modified_Bondi[mol.atom_charges()]*1.2
    rng = np.random.default_rng(1901)
    dx, dr = rng.normal(size=xyz.shape), rng.normal(size=3)

    def surface(t):
        return drop.build(xyz+t*dx, radii+t*dr, 590, **CONFIG)

    s = surface(0.)
    active = s._state['area_slope'] > 1.01
    assert active.any()
    weights = dict(area=active.astype(float), exponent=.03*active)
    g, r = s.adjoint(**weights)
    expected = np.sum(dx*g)+dr @ r

    def value(t):
        other = surface(t)
        np.testing.assert_array_equal(other['anchor'], s['anchor'])
        return weights['area'] @ other['area']+weights['exponent'] @ other['charge_exp']

    errors = [(value(h)-value(-h))/(2*h)-expected for h in (1.e-4, 5.e-5)]
    assert abs((4.*errors[1]-errors[0])/3.) < 2.e-7


def test_pressure_volume_hessian():
    mol = _molecule()
    dx = np.random.default_rng(1902).normal(size=(3, 3))*.2

    def build(t):
        moved = mol.set_geom_(mol.atom_coords()+t*dx, unit='Bohr', inplace=False)
        return pressure.Pressure(moved, pv=2., surface_discretization_method='DROP',
                                 lebedev_order=41, **CONFIG).build()

    base = build(0.)
    assert base.surface['ng'] == 590
    hd = np.einsum('abxy,by->ax', base.volume_hessian(), dx)
    h = 1.e-4
    samples = [build(sign*h).surface for sign in (1., -1.)]
    for s in samples:
        np.testing.assert_array_equal(s['anchor'], base.surface['anchor'])
    fd = (samples[0].volume_gradient()-samples[1].volume_gradient())/(2.*h)
    np.testing.assert_allclose(hd, fd, atol=3.e-6, rtol=2.e-6)


def test_hard_cutoff_and_round_trip():
    w = 4.*np.pi*gen_grid.MakeAngularGrid(110)[:, 3]
    s = drop.build([[0., 0., 0.]], [3.], 110, scheme='ORCA7', wleb_prune=0,
                   drop_tolerance=w.min()/.05)
    assert s.pruning_info['anchor_margin'] < 1.e-10
    with pytest.raises(ValueError, match='hard cutoff'):
        s.volume_gradient()
    mol = _molecule()
    mf = moist.attach(scf.RHF(mol), lebedev_order=17, **CONFIG)
    m = moist.Continuum(mol, **mf.with_solvent.settings())
    assert m.wleb_prune == 5
    assert m.drop_tolerance is None
    wet = pressure.attach(mf, pv=4.)
    assert wet.with_pressure.wleb_prune == 5
    with pytest.raises(ValueError, match='share'):
        pressure.attach(mf, pv=4., wleb_prune=4)


@pytest.mark.parametrize('settings', [
    dict(wleb_prune=-1), dict(wleb_prune=6), dict(wleb_prune=True), dict(wleb_prune=2.),
    dict(wleb_prune=5, scheme='MOIST2'), dict(wleb_prune=4, cavity='ISWIG'),
    dict(wleb_prune=2, drop_tolerance=1.e-10), dict(wleb_prune=0, drop_tolerance=0.),
    dict(wleb_prune=0, drop_tolerance=np.inf), dict(drop_tolerance=1.e-10)])
def test_validation(settings):
    with pytest.raises(ValueError, match='wleb_prune|drop_tolerance'):
        moist.Continuum(_molecule(), **dict({'scheme': 'ORCA7'}, **settings))



def test_sibling_normalization():
    # The first anchor loses one projection. Its surviving probabilities
    # must still sum to one before the geometric gate is applied.
    row = np.array([0, 0, 0, 1, 1])
    raw = np.array([.6, .39995, .00005, .31, .69])
    tau = .005
    phi = -tau*np.log(raw)
    mask, gap = drop._select_branches(row, phi, tau, 1.e-4)
    np.testing.assert_array_equal(mask, [True, True, False, True, True])
    assert gap == pytest.approx(.5)
    retained = phi[mask].reshape(2, 2)
    w, derivative, _ = drop._softmax(retained, np.ones_like(retained), tau)
    wanted = raw[mask].reshape(2, 2)
    np.testing.assert_allclose(w, wanted/wanted.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(derivative.sum(axis=1), 0., atol=3.e-14)


def test_projection_competition():
    a = np.arange(6)*np.pi/3.
    x = 6.08*np.c_[np.cos(a), np.sin(a), .1*np.cos(3.*a)]
    dx = np.random.default_rng(331).normal(size=x.shape)*.2

    def surface(step):
        return drop.build(x+step*dx, np.full(len(x), 3.), 50, **CONFIG)

    base = surface(0.)
    assert base.pruning_info['removed_siblings'] > 0
    assert max(idx.shape[1] for idx, *_ in base._state['shares']) > 1
    h = 2.e-5
    a, b = surface(h), surface(-h)
    for s in (a, b):
        np.testing.assert_array_equal(s['anchor'], base['anchor'])
    fd = (a.volume()-b.volume())/(2.*h)
    assert abs(np.sum(base.volume_gradient()*dx)-fd) < 2.e-6
