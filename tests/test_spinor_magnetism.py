"""Static magnetic curvature of a Dirac Kramers pair."""
from dataclasses import fields

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import spinor_magnetism as bench
from electrolites import spinor_magnetism as sm


@pytest.mark.parametrize('pair', [0, 1])
@pytest.mark.parametrize('label', ['H', 'H2+', 'HeH', 'H3', 'LiH'])
@pytest.mark.parametrize('exponent', ['charge', 4.7])
def test_re_diagonalized_and_sum(label, pair, exponent):
    r = bench.check(label, pair=pair, exponent=exponent)
    for block in ['negative', 'electronic']:
        for prop in ['chi', 'sigma']:
            assert r[block+'_'+prop] < 5.e-12
    assert r['energy'] < 5.e-12
    assert r['chi_fd'] < 5.e-9
    assert r['sigma_fd'] < 5.e-10


def test_empty_virtual_and_atoms():
    mol = gto.M(atom='H .3 .2 .21', spin=1, basis='sto-3g', verbose=0)
    x = sm.one_electron(mol)
    assert_allclose(x.origin, mol.atom_coord(0))
    assert_allclose(x.electronic.shielding, 0.)
    assert_allclose(x.electronic.magnetizability, 0.)
    assert x.negative.isotropic < 0.
    assert x.negative.isotropic_ppm[0] > 0.
    y = sm.one_electron(mol, ())
    assert y.shielding.shape == (0, 3, 3)
    assert y.isotropic_ppm.shape == (0,)
    assert_allclose(x.magnetizability, y.magnetizability)


@pytest.mark.parametrize('cart', [False, True])
def test_covariance(cart):
    mol = gto.M(atom='H 0 .2 .1; He .7 .3 -.4', spin=1, charge=2,
                basis='6-31g**', cart=cart, verbose=0)
    origin = np.array([.3, -.2, .13])
    shift = np.array([2., -1.4, .23])
    x = sm.one_electron(mol, [1, 0], origin=origin, light_speed=12.)
    y = sm.one_electron(mol, origin=origin+shift, light_speed=12.)
    assert x.atoms == (1, 0)
    assert x.zeta == (0., 0.)
    assert np.max(abs(x.magnetizability-y.magnetizability)) > 1.e-3
    assert np.max(abs(x.shielding-y.shielding[::-1])) > 1.e-7
    # Translation of the common origin along with the centers.
    moved = mol.set_geom_(mol.atom_coords()+shift, unit='Bohr', inplace=False)
    z = sm.one_electron(moved, origin=origin+shift, light_speed=12.)
    for a, b in zip((x, x.negative, x.electronic), (z, z.negative, z.electronic), strict=True):
        assert_allclose(a.magnetizability, b.magnetizability, atol=1.e-11, rtol=1.e-11)
        assert_allclose(a.shielding, b.shielding[::-1], atol=1.e-12, rtol=1.e-11)
        assert_allclose(a.isotropic_ppm, b.isotropic_ppm[::-1], atol=1.e-7)
        assert_allclose(a.magnetizability.T, a.magnetizability, atol=1.e-15)
    if not cart:
        r = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
        rotated = mol.set_geom_(mol.atom_coords()@r, unit='Bohr', inplace=False)
        u = sm.one_electron(rotated, origin=origin@r, light_speed=12.)
        assert_allclose(u.shielding[::-1], r.T@x.shielding@r, atol=2.e-12)
        assert_allclose(u.magnetizability, r.T@x.magnetizability@r, atol=2.e-11)


@pytest.mark.parametrize('z', [1, 2, 5, 10, 20, 40, 60, 80])
def test_radial_sternheimer(z):
    r = bench.ion(z, n=12, low=-2, high=3)
    assert abs(r['radial_chi']) < 1.e-10
    assert abs(r['radial_sigma']) < 1.e-10
    assert r['chi_anisotropy'] < 1.e-11
    assert r['sigma_anisotropy'] < 1.e-11


def test_point_nucleus_convergence():
    for z in (1, 20, 80):
        alpha = z*z*np.geomspace(1.e-5, 1.e24, 120)
        e, chi, sigma = bench.radial(z, alpha)
        assert abs(chi/bench.CHI[z]-1) < 1.e-9
        assert abs(sigma/bench.exact_shielding(z)-1) < 4.e-8
        assert abs(e+z*z/(1.+np.sqrt(1.-(z/bench.C)**2))) < 4.e-8
    with pytest.raises(ValueError):
        bench.exact_shielding(120)


def test_closed_form():
    pytest.importorskip('mpmath')
    for z in (1, 40, 80):
        assert_allclose(bench.exact_chi(z), bench.CHI[z], rtol=5.e-13, atol=0.)


def test_magnetization():
    mol = bench.molecule('LiH')
    point = sm.one_electron(mol, atoms=(0,), magnetization='point')
    gaussian = sm.one_electron(mol, atoms=(0,), magnetization=5.)
    default = sm.one_electron(mol, atoms=(0,))
    assert default.zeta[0] > 1.e3
    assert np.max(abs(point.ppm-default.ppm)) > 1.e-10
    assert np.max(abs(point.ppm-gaussian.ppm)) > 1.
    for res in (point, gaussian, default):
        for item in fields(sm.Tensors):
            v, a, b = [getattr(r, item.name) for r in (res, res.electronic, res.negative)]
            assert_allclose(v, a+b)
        assert_allclose(point.magnetizability, res.magnetizability, atol=1.e-12)


@pytest.mark.parametrize('options,error', [
    (dict(pair=-1), ValueError), (dict(pair=12), ValueError),
    (dict(origin=[0, 1]), ValueError), (dict(atoms=[0, 0]), ValueError),
    (dict(atoms=[True]), ValueError), (dict(magnetization=0.), ValueError),
    (dict(gpu='cpu'), TypeError), (dict(max_memory=.0001), MemoryError)])
def test_guards(options, error):
    with pytest.raises(error):
        sm.one_electron(bench.molecule('H'), **options)


def test_gauge_translation_equals_static_current():
    # At an inversion center both uniform and dipole magnetic operators
    # are even. Shifting the common gauge adds the odd velocity operator.
    mol = bench.molecule('H')
    a = np.array([.37, -.29, .1])
    p = mol.atom_coord(0)
    u, v = [sm.one_electron(mol, light_speed=12., origin=o) for o in (p, p+a)]
    t = sm.spec.one_electron(mol, light_speed=12., origin=p, quadrupole=False)
    cross = np.cross(a, np.eye(3)).T
    for negative in (True, False):
        x, y = (u, v) if negative else (u.electronic, v.electronic)
        k = t.response(negative=negative).velocity_static
        assert_allclose(y.magnetizability-x.magnetizability, .25*cross@k@cross.T,
                        atol=1.e-12)
        assert_allclose(x.shielding, y.shielding, atol=1.e-12)
