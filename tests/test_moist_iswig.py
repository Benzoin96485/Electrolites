"""Whole-product iSwiG screening, point identities and derivative limits."""
import math

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import gen_grid
from pyscf.solvent import pcm

from benchmarks.isodensity_orca import WATER, _direction
from electrolites import drop, moist, moist_hessian, pressure
from electrolites._pressure_hessian import _check_spheres


def molecule():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


def move(mol, t):
    return mol.set_geom_(mol.atom_coords()+t*_direction(), unit='Bohr', inplace=False)


def surface(mol, **kw):
    return drop.for_molecule(mol, 110, method='ISWIG', **kw)


@pytest.mark.parametrize('fcut,acut', [(1.e-10, 0.), (1.e-24, 0.), (.5, 0.),
                                        (.5, .01), (.1, 1.1)])
def test_scalar_product(fcut, acut):
    mol = molecule()
    s = surface(mol, cut_f=fcut, cut_a=acut)
    radii = 1.2*pcm.modified_Bondi[mol.atom_charges()]
    centers = mol.atom_coords()
    grid = gen_grid.MakeAngularGrid(110)
    rows = []
    for a, center in enumerate(centers):
        for i, point in enumerate(grid):
            x = center+radii[a]*point[:3]
            base = 4.*math.pi*point[3]*radii[a]**2
            xi = pcm.XI[110]/math.sqrt(base)
            switch = 1.
            for b in range(len(centers)):
                if a != b:
                    r = math.dist(x, centers[b])
                    switch *= .5*(math.erfc(xi*(radii[b]-r))+math.erfc(xi*(radii[b]+r)))
            if (base*switch > acut if acut else switch > fcut):
                rows.append((a*110+i, switch, base*switch, xi))
    index, switch, area, xi = np.asarray(rows).T
    np.testing.assert_array_equal(index, s['raw_index'])
    np.testing.assert_allclose(switch, s['switch_fun'], atol=0., rtol=2.e-12)
    np.testing.assert_allclose(area, s['area'], atol=0., rtol=2.e-12)
    np.testing.assert_allclose(xi, s['charge_exp'], atol=1.e-13, rtol=0.)
    if fcut < 1.e-20:
        assert min(switch) < 1.e-20
    _check_spheres(s)


def test_default_and_pressure():
    mol = molecule()
    native = surface(mol, cut_a=0.)
    plain = surface(mol)
    assert len(native['area']) == 248
    assert len(plain['area']) == 245 and 'cut_f' not in plain
    assert native['cut_f'] == 1.e-10
    mf = moist.attach(scf.RHF(mol), cavity='ISWIG', cut_f=.5, cut_a=.01, lebedev_order=17)
    assert mf.with_solvent.settings() == moist.Continuum(mol, **mf.with_solvent.settings()).settings()
    wet = pressure.attach(mf, gostshyp=10., pv=2.)
    load = wet.with_pressure
    assert load.cut_a == .01 and load.cut_f == .5
    load.build()
    np.testing.assert_array_equal(load.surface['raw_index'], surface(mol, cut_a=.01)['raw_index'])
    with pytest.raises(ValueError, match='set cut_a'):
        pressure.attach(mf, pv=2., cut_a=.1)
    load.cut_a = .1
    with pytest.raises(ValueError, match='stale'):
        load.volume_hessian()


@pytest.mark.parametrize('key,field', [('cut_f', 'switch_fun'), ('cut_a', 'area')])
def test_exact_and_near_cutoff(key, field):
    mol = molecule()
    s = surface(mol, cut_a=0.)
    j = np.argmin(abs(s['switch_fun']-.3))
    pivot = s[field][j]
    idx = s['raw_index'][j]
    for x in (1.-1.e-8, 1., 1.+1.e-8):
        cut = surface(mol, **{key: pivot*x})
        assert (idx in cut['raw_index']) == (x < 1.)
        assert cut['cutoff_margin'] < 1.e-6
        with pytest.raises(ValueError, match='hard cutoff'):
            cut.volume_gradient()
        with pytest.raises(ValueError, match='hard cutoff'):
            _check_spheres(cut)


def test_changed_angular_identity():
    from electrolites.isodensity_hessian import _change
    mol = molecule()
    center = surface(mol, cut_f=.0263)
    assert _change(center, surface(move(mol, -.002), cut_f=.0263)) == 'active sphere points'
    assert _change(center, surface(move(mol, -.00025), cut_f=.0263)) is None
    center['raw_index'][1] += 1
    with pytest.raises(ValueError, match='modified'):
        _check_spheres(center)


@pytest.mark.parametrize('kw', [dict(cut_f=1.e-24), dict(cut_f=.5, cut_a=.01)])
def test_point_and_radius_derivatives(kw):
    mol = molecule()
    x = mol.atom_coords()
    r = 1.2*pcm.modified_Bondi[mol.atom_charges()]
    s = drop.spheres(x, r, 110, **kw)
    rng = np.random.default_rng(552)
    dr = rng.normal(size=r.shape)
    terms = dict(coords='grid_coords', normals='norm_vec', area='area', switch='switch_fun',
                 exponent='charge_exp', curvature='mean_curvature')
    w = {key: rng.normal(size=s[name].shape) for key, name in terms.items()}
    atoms, radii = s.adjoint(**w)

    def value(t):
        other = drop.spheres(x+t*_direction(), r+t*dr, 110, **kw)
        np.testing.assert_array_equal(s['raw_index'], other['raw_index'])
        return sum((w[k]*other[n]).sum() for k, n in terms.items())

    h = 1.e-5
    assert abs(atoms.sum(axis=0)).max() > 1.e-4
    np.testing.assert_allclose(atoms.sum(axis=0), w['coords'].sum(axis=0), rtol=0., atol=2.e-12)
    prediction = (atoms*_direction()).sum()+radii @ dr
    assert abs((value(h)-value(-h))/(2.*h)-prediction) < 3.e-6


@pytest.mark.parametrize('kw', [
    dict(cut_f=0.), dict(cut_f=1.), dict(cut_f=np.inf), dict(cut_a=-.01),
    dict(cut_f=0., cut_a=.5), dict(cut_a=False), dict(cut_f=True), dict(cut_a=np.nan),
    dict(cut_f='1.e-4')])
def test_invalid_cutoffs(kw):
    mol = molecule()
    for call in (lambda: surface(mol, **kw),
                 lambda: moist.Continuum(mol, cavity='ISWIG', **kw),
                 lambda: pressure.Pressure(mol, pv=1., **kw)):
        with pytest.raises(ValueError, match='cut_f'):
            call()


def test_reject_incompatible_controls():
    mol = molecule()
    for method in ('SWIG', 'ISODENSITY', 'DROP'):
        with pytest.raises(ValueError, match='fixed-radius ISWIG'):
            moist.Continuum(mol, cavity=method, cut_a=.1)
        with pytest.raises(ValueError, match='fixed-radius ISWIG'):
            pressure.Pressure(mol, pv=1., surface_discretization_method=method, cut_f=.1)
    with pytest.raises(ValueError, match='fixed-radius ISWIG'):
        moist.Continuum(mol, cavity='ISWIG', cut_a=.1, radii=lambda m: None)
    with pytest.raises(ValueError, match='DRACO'):
        drop.spheres(mol.atom_coords(), np.full(3, 2.), 110, switch_cutoff=.1, cut_f=.1)
    with pytest.raises(ValueError, match='entire surface'):
        surface(mol, cut_a=100.)


@pytest.mark.parametrize('method,settings,cut', [
    ('C-PCM', {}, dict(cut_f=1.e-24)),
    ('IEF-PCM', {}, dict(cut_a=.01)),
    ('LPB', dict(kappa=.25), dict(cut_f=.01)),
    ('DPCM', {}, dict(cut_f=.01)),
    ('SLIC', dict(slic=moist.SLIC_WATER), dict(cut_f=.001)),
    ('NLE', dict(eps_inf=1.7, correlation_length=12.), dict(cut_f=.1, cut_a=.01))])
def test_simultaneous_geometry_and_density(method, settings, cut):
    m = molecule()
    dm = scf.RHF(m).run().make_rdm1()
    dx = _direction()
    x = np.random.default_rng(629).normal(size=dm.shape)
    dd = .01*(x+x.T)

    def solvent(mol):
        return moist.Continuum(mol, method, cavity='ISWIG', lebedev_order=11,
                               point_potential=True, **cut, **settings)

    s = solvent(m)
    result = moist_hessian.fixed_derivatives(dm, solvent=s)
    s.kernel(dm)
    ids = s.surface['raw_index']
    gx = np.einsum('abxy,by->ax', result['hessian'], dx)
    gx += np.einsum('axij,ij->ax', result['fock1'], dd)
    fx = np.einsum('axij,ax->ij', result['fock1'], dx)+result['response'](dd)
    target = np.r_[(result['gradient']*dx).sum()+(result['fock']*dd).sum(),
                   gx.ravel(), fx.ravel()]

    def sample(t):
        other = solvent(move(m, t))
        p = dm+t*dd
        energy, fock = other.kernel(p)
        np.testing.assert_array_equal(ids, other.surface['raw_index'])
        return np.r_[energy, other.grad(p).ravel(), fock.ravel()]

    h = .0001
    numerical = (8.*(sample(h)-sample(-h))-sample(2*h)+sample(-2*h))/(12.*h)
    np.testing.assert_allclose(numerical, target, rtol=0., atol=2.e-8)


def test_gost_and_volume_hessian():
    mol = molecule()
    dm = scf.RHF(mol).run().make_rdm1()

    def build(t):
        return pressure.Pressure(move(mol, t), gostshyp=10., pv=2., lebedev_order=11,
                                 cut_f=.5, cut_a=.01)

    p = build(0.)
    p.kernel(dm)
    hh, ff = p.fixed_derivatives(dm)
    dx = _direction()
    hg = np.einsum('abxy,by->ax', hh, dx)
    hf = np.einsum('axij,ax->ij', ff, dx)

    def sample(t):
        other = build(t)
        _, f = other.kernel(dm)
        np.testing.assert_array_equal(p.surface['raw_index'], other.surface['raw_index'])
        return np.r_[other.grad(dm).ravel(), f.ravel()]

    h = 5.e-5
    np.testing.assert_allclose((sample(h)-sample(-h))/(2*h), np.r_[hg.ravel(), hf.ravel()],
                               rtol=0., atol=1.e-8)
