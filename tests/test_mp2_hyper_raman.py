"""Controls on analytic third-order density response and isotropic light scattering."""
from copy import copy
from itertools import permutations
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import mp2_hyper_raman as checks, mp2_hyper_raman_orca as native
from benchmarks import mp2_raman_orca, mp2_vcd as demo
from electrolites import mp2_hyper_raman as hr, mp2_raman
from electrolites._mp2_cubic import _directions, _expand


@pytest.mark.parametrize('geom,frozen', [(demo.WATER, 0), (demo.WATER, 1),
                                          (mp2_raman_orca.CO, 2), (demo.PEROXIDE, 0)])
def test_independent_derivatives(geom, frozen):
    trial = checks.check(demo.reference(geom), frozen, .007)
    assert trial['permutation'] < 1.e-8 and trial['translation'] < 1.e-8
    assert trial['energy'] < .002
    assert trial['gradient'] < 2.e-5
    assert trial['beta_field'] < 2.e-6 and trial['beta_displacement'] < 2.e-6


def isotropic(b):
    """Direct SO(3) average with a Gauss rule in cos(theta) and two analyzers."""
    cost, weight = np.polynomial.legendre.leggauss(6)
    vv = hv = 0.
    for p in np.arange(14)*2*np.pi/14:
        s, c = np.sin(p), np.cos(p)
        for z, w in zip(cost, weight, strict=True):
            r = np.sqrt(1-z*z)
            v, e = np.array([r*c, r*s, z]), np.array([-s, c, 0.])
            # Averaging over two transverse axes integrates the independent
            # rotation about the incoming polarization for a squared signal.
            mu = np.einsum('mijk,j,k->mi', b, v, v)
            vv += w*(mu @ v)**2/28
            hv += w*((mu @ e)**2+(mu @ np.cross(v, e))**2)/56
    return vv, hv


def test_exact_cubic_basis():
    rng = np.random.default_rng(4145)
    raw = rng.normal(size=(5, 3, 3, 3))
    b = sum(raw.transpose(0, *s) for s in permutations(range(1, 4)))/6
    d = _directions()
    directional = np.einsum('bijk,mi,mj,mk->mb', b, d, d, d)
    assert_allclose(_expand(d, directional, 3), b, rtol=0, atol=2.e-14)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_rotations_and_origins(sign):
    m = gto.M(atom='He .2 0 0; H 0 .08 1.45', unit='bohr', charge=1,
              basis='6-31g', verbose=0)
    r = Rotation.from_rotvec([.41, -.35, .87]).as_matrix()
    r[:, 1] *= sign
    t = [.6, -.1, .2]
    m2 = m.set_geom_(m.atom_coords() @ r+t, unit='bohr', inplace=False)
    a, b = [hr.tensors(demo.solve(mol)) for mol in (m, m2)]
    assert_allclose(b['dipole'], a['dipole'] @ r+t, atol=1.e-8)
    assert_allclose(b['gamma'], np.einsum('abcd,aw,bx,cy,dz->wxyz', a['gamma'], r, r, r, r),
                    rtol=0., atol=2.e-7)
    assert_allclose(b['derivative'], np.einsum('mabcd,aw,bx,cy,dz->mwxyz', a['derivative'],
                                              r, r, r, r), rtol=0., atol=2.e-7)
    assert_allclose(a['gamma_average'], b['gamma_average'], atol=1.e-8)
    for p in permutations(range(4)):
        assert_allclose(a['gamma'], a['gamma'].transpose(*p), atol=1.e-12)


def test_full_calculation_and_orientations():
    mf = demo.reference(demo.WATER, '6-31g')
    data = hr.kernel(mf, frozen=1, laser_nm=1064.)
    direct = mp2_raman.kernel(mf, frozen=1)
    elec = hr.electric(mf, frozen=1)
    assert 'derivative' not in elec
    assert_allclose(elec['gamma'], data['gamma'], atol=2.e-10)
    for key in ('dipole', 'alpha', 'beta', 'e_corr', 'frequency', 'hessian'):
        assert_allclose(data[key], direct[key], rtol=0, atol=2.e-9, err_msg=key)
    vv, hv = isotropic(data['tensor'])
    assert_allclose(data['vv'], vv, atol=2.e-11)
    assert_allclose(data['hv'], hv, atol=2.e-11)
    assert_allclose(data['activity'], vv+hv)
    assert_allclose(data['stokes'], data['stokes_vv']+data['stokes_hv'])
    assert_allclose(data['stokes_hv']/data['stokes_vv'], data['depolarization'])
    modes = hr.kernel(mf, hessian=data['hessian'], frozen=1, frequency_scale=.95)
    assert 'hessian' not in modes and 'stokes' not in modes
    assert_allclose(modes['frequency'], .95*data['frequency'])
    assert_allclose(modes['tensor'], data['tensor'])
    avg = np.einsum('iijj->', data['gamma'])/5
    assert_allclose(data['gamma_average'], avg)


def test_inversion_isotope_and_scattered_frequency():
    m = gto.M(atom='H 0 0 0; H 0 0 1.4', basis='6-31g', unit='bohr', verbose=0)
    a = hr.kernel(demo.solve(m), mass=[1., 1.])
    assert len(a['frequency']) == 1 and a['frequency'][0] > 0
    assert_allclose(a['beta'], 0., atol=1.e-10)
    assert_allclose(a['activity'], 0., atol=1.e-18)
    h = a['hessian']
    t = np.zeros_like(a['derivative'])
    t[:, 2, 2, 2, 2] = [1., -1.]
    w = a['frequency'][0]
    b = hr.modes(m, h, t, mass=[1., 1.], laser_nm=1.e7/(.75*w))
    # Above the incident wavenumber but below its second harmonic.
    assert b['stokes'][0] > 0
    assert_allclose(b['vv'], 2./7)
    assert_allclose(b['hv'], 2./35)
    assert_allclose(b['depolarization'], .2)
    c = hr.modes(m, h, t, mass=[2., 2.], laser_nm=1.e7/(.2*w))
    assert_allclose(c['frequency'], w/np.sqrt(2))
    assert_allclose(c['activity'], .5*b['activity'])
    assert c['stokes'][0] == 0.
    assert hr.modes(m, -h, t, laser_nm=1064.)['stokes'][0] == 0.
    assert hr.modes(m, h, 0.*t)['depolarization'][0] == 0.


def test_guards():
    mf = demo.reference(demo.WATER)
    h = np.eye(9)
    t = np.zeros((3, 3, 3, 3, 3))
    for kw in [dict(laser_nm=0.), dict(laser_nm=532., temperature=-1.),
               dict(frequency_scale=True), dict(mass=[1, 1]), dict(frequency_scale=np.nan)]:
        with pytest.raises(ValueError):
            hr.modes(mf.mol, h, t, **kw)
    for invalid in (t[1], t+np.inf):
        with pytest.raises(ValueError):
            hr.modes(mf.mol, h, invalid)
    t[0, 2, 1, 2, 1] = 1.
    with pytest.raises(ValueError, match='symmetric'):
        hr.modes(mf.mol, h, t)
    with pytest.raises(ValueError, match='frozen'):
        hr.electric(mf, frozen=True)
    other = copy(mf)
    other.max_memory = 0.
    with pytest.raises(MemoryError, match='in-core'):
        hr.tensors(other)


@pytest.mark.parametrize('name', native.CASES)
def test_external_response(name):
    data = json.loads(native.DATA.read_text())
    assert set(data) == {k for k, _ in native.inputs()}
    errors = native.compare(data, name)
    assert errors['gradient'] < .0023 and errors['dipole'] < .009
    assert errors['energy'] < .05
    if 'alpha' in errors:
        assert errors['alpha'] < .000016
    assert errors['scf'] < 1.1e-10
    assert errors['gradient'] < errors['standard']['gradient']/30
    assert errors['wide']['gradient'] < .0002
    assert errors['wide']['dipole'] < .0013
