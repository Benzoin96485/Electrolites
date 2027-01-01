"""Coupled magnetic response in a fixed, common RKB gauge."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import spinor_magnetic_response as ref
from electrolites import spinor_magnetic_response as mr, x2c_spinor as sp
from electrolites import spinor_doublet as sd


def solve(m):
    return sp.solve(m, light_speed=12., conv_tol=1.e-13, conv_tol_grad=1.e-11)


@pytest.mark.parametrize('key,negative', product(['HeH', 'LiH', 'water', 'H'], [True, False]))
@pytest.mark.parametrize('exponent', ['point', 4.7])
def test_spherical_rpa(key, negative, exponent):
    v = ref.check(key, negative=negative, exponent=exponent,
                  displacement=(key != 'H' and exponent == 'point'))
    assert v['alpha'] < 3.e-9
    assert v['density'] < 3.e-9
    if key != 'H':
        assert v['static'] < 2.e-10
        assert v['static_dm'] < 2.e-10
        if negative and exponent == 'point':
            for k in ('field', 'nuclear', 'both'):
                assert v[k] < 8.e-8
                assert v[k+'_curvature'] < 8.e-8
                assert v[k+'_dm'] < 3.e-7


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('gaussian', [False, True])
def test_cartesian_frames(cart, gaussian):
    m = gto.M(atom='He .1 .2 .12; H .07 -.22 .91', charge=1, basis='6-31g**',
              nucmod='gauss' if gaussian else None, cart=cart, verbose=0)
    r = Rotation.from_rotvec([.76, .32, -.7]).as_matrix()
    shift = np.array([.2, 1.5, -.7])
    n = m.set_geom_(m.atom_coords()@r+shift, unit='Bohr', inplace=False)
    args = dict(frequency=[.11, -.11, 0.], damping=.003)
    origin = np.array([.24, -.19, .7])
    s = solve(m)
    x = mr.kernel(s, atoms=[1, 0], origin=origin, **args)
    y = solve(n).magnetic_response(origin=origin@r+shift, **args)
    assert x.zeta == tuple(reversed(y.zeta))
    assert (x.zeta[0] > 0.) == gaussian
    assert x.rkb_density is None and x.nuclear_density is None
    assert_allclose(x.magnetizability[0], x.magnetizability[1].conj(), atol=1.e-12)
    assert_allclose(x.shielding[0], x.shielding[1].conj(), atol=1.e-12)
    assert_allclose(x.shielding, x.reverse_shielding, atol=1.e-12)
    assert_allclose(r.T @ x.magnetizability @ r, y.magnetizability, atol=2.e-10)
    assert_allclose(x.isotropic, y.isotropic, atol=2.e-10)
    assert_allclose(r.T @ x.shielding @ r, y.shielding[:, ::-1], atol=1.e-11)
    assert_allclose(x.isotropic_ppm, y.isotropic_ppm[:, ::-1], atol=1.e-5)
    z = s.magnetic_response(**args)
    assert_allclose(z.origin, np.average(m.atom_coords(), weights=m.atom_charges(), axis=0))
    assert np.max(abs(z.magnetizability-x.magnetizability)) > .01


@pytest.mark.parametrize('negative', [False, True])
def test_density_and_signs(negative):
    s = solve(ref.molecule('water'))
    x = s.magnetic_response([0., .12], negative=negative, density=True, atoms=(2, 0))
    sys = s._system
    op = .5*sd._zeeman(sys, x.origin)
    n = np.stack([sd._nuclear(sys, k, 0.)/sys.c**2 for k in x.atoms])
    assert x.rkb_density.shape == (2, 3, 4*s.mol.nao, 4*s.mol.nao)
    assert x.nuclear_density.shape == (2, 2, 3, 4*s.mol.nao, 4*s.mol.nao)
    assert_allclose(x.magnetizability, -np.einsum('apq,wbqp->wab', op, x.rkb_density),
                    atol=2.e-12)
    assert_allclose(x.shielding, np.einsum('kapq,wbqp->wkba', n, x.rkb_density),
                    atol=2.e-12)
    assert_allclose(x.reverse_shielding, np.einsum('bpq,wkaqp->wkba', op, x.nuclear_density),
                    atol=2.e-12)
    assert_allclose(x.response.rkb_density[0], x.response.rkb_density[0].conj().swapaxes(-2, -1),
                    atol=2.e-12)
    assert_allclose(np.einsum('pq,waqp->wa', sd._metric(sys), x.response.rkb_density), 0., atol=1.e-11)
    assert x.response.nullity.max() == 0
    assert x.response.residual.max() < 1.e-10
    assert x.response.symmetry_error < 1.e-10


def test_one_electron():
    s = solve(ref.molecule('H'))
    with pytest.raises(ArithmeticError, match='driven'):
        s.magnetic_response()
    x = s.magnetic_response(.11, damping=.006)
    assert np.max(abs(x.shielding-x.reverse_shielding)) > 1.e-4
    y = s.magnetic_response(density=True, fixed_axis=True)
    spin = np.einsum('ipq,aqp->ai', sd._spin(s._system), y.response.rkb_density)
    assert_allclose(np.cross(spin, y.response.spin_axis), 0., atol=1.e-12)
    assert np.isfinite(y.isotropic)


def test_zero_dimension():
    s = solve(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    x = s.magnetic_response(negative=False, density=True)
    assert x.response.dimension == 0
    assert_allclose(x.response.alpha, 0.)
    assert_allclose(x.response.rkb_density, 0.)
    y = s.magnetic_response(atoms=[], density=True)
    assert y.isotropic.real < -.15
    assert y.isotropic_ppm.shape == (0,)
    assert y.nuclear_density.shape == (0, 3, 4, 4)
    assert y.reverse_shielding.shape == (0, 3, 3)
    assert_allclose(y.magnetizability, s.magnetic_response().magnetizability, atol=1.e-14)


@pytest.mark.parametrize('kwargs', [
    dict(damping=-.1), dict(frequency=[]), dict(negative=2), dict(fixed_axis=True),
    dict(atoms=[1, 1]), dict(atoms=[2]), dict(origin=[0, 0]), dict(magnetization=0),
    dict(density=1), dict(max_memory=np.inf),
])
def test_guards(kwargs):
    with pytest.raises((TypeError, ValueError)):
        solve(ref.molecule('HeH')).magnetic_response(**kwargs)


def test_invalid_reference():
    with pytest.raises(TypeError):
        mr.kernel(ref.molecule('LiH'))
    s = solve(ref.molecule('LiH'))
    with pytest.raises(MemoryError, match='response'):
        s.magnetic_response(max_memory=.01)
    with pytest.raises(ValueError, match='converge'):
        replace(s, rkb_density=s.rkb_density*.97).magnetic_response()
    s.mol.set_geom_(s.mol.atom_coords()*1.01, unit='Bohr')
    with pytest.raises(ValueError, match='changed'):
        s.magnetic_response()
