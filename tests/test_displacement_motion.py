"""Spatial charge transport and the accompanying polar derivative."""
import json

import numpy as np
import pytest
from pyscf import gto, scf
from scipy.integrate import trapezoid

from benchmarks import displacement_motion as bench
from benchmarks import displacement_motion_orca as native
from benchmarks.spinor_hessian import _diff, molecule
from electrolites import displacement_motion as motion
from electrolites import eda_displacement as cd
from electrolites import vibrations
from electrolites import x2c_spinor as sp

KEYS = ('charge', 'density', 'electrons', 'first_moment')


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('mode', ['bond', 'fraction', 'custom'])
def test_gaussians(cart, mode):
    m = gto.M(atom='C .16 .2 -.1; H .31 .1 .56', basis='cc-pvdz', spin=1,
              cart=cart, verbose=0)
    xyz = m.atom_coords()
    rng = np.random.default_rng(82)
    v = rng.normal(size=xyz.shape)
    a = rng.normal(size=(2, m.nao, m.nao))
    d, dd = (a+a.transpose(0, 2, 1))*.5
    z = np.array([1., .5, -.1, 0., .5])
    o, axis, do, da = rng.normal(size=(4, 3))
    frame = (dict(origin=o, axis=axis, origin_derivative=do, axis_derivative=da)
             if mode == 'custom' else dict(bond=(0, 1), fractional=mode == 'fraction'))
    result = motion.project(m, d, z, v, dm1=dd, **frame)

    def displaced(t):
        p = xyz+t*v
        q = m.set_geom_(p, unit='Bohr', inplace=False)
        x, n = (o+t*do, axis+t*da) if mode == 'custom' else (p[0], p[1]-p[0])
        distances = z*np.linalg.norm(n) if mode == 'fraction' else z
        g = cd.project(q, d+t*dd, distances, origin=x, axis=n)
        return tuple(getattr(g, key) for key in KEYS)+(g.axis, g.origin, g.distances)

    fd = _diff(displaced, 1.e-4)
    for key, value in zip(KEYS, fd[:4], strict=True):
        np.testing.assert_allclose(getattr(result.derivative, key)[0], value,
                                   atol=1.e-9, rtol=0.)
    for name, value in zip(('axis', 'origin', 'distance'), fd[4:], strict=True):
        np.testing.assert_allclose(getattr(result, name+'_derivative')[0], value,
                                   atol=1.e-10, rtol=0.)


def test_rigid_transform_and_orientation():
    m = molecule('water')
    mf = bench._scalar(m, 'HF', False)
    t = np.tile([.4, .2, -.5], (m.natm, 1))
    w = np.cross([.42, -.23, .19], m.atom_coords())
    z = np.linspace(-.8, 1.8, 9)
    s = motion.kernel(mf, z, [t, w, 2*t-.5*w, 0*t], bond=(0, 1), fractional=True)
    assert max(np.max(abs(getattr(s.derivative, key))) for key in KEYS) < 2.e-9
    assert np.max(abs(s.dipole)) < 2.e-9
    v = np.random.default_rng(105).normal(size=t.shape)
    pos = motion.kernel(mf, z, [v, -4*v], bond=(0, 1), fractional=True)
    neg = motion.kernel(mf, 1-z, v, bond=(1, 0), fractional=True)
    np.testing.assert_allclose(pos.derivative.charge[0], -neg.derivative.charge[0], atol=3.e-10)
    np.testing.assert_allclose(pos.derivative.density[0], neg.derivative.density[0], atol=3.e-10)
    np.testing.assert_allclose(pos.dipole[0], -neg.dipole[0], atol=3.e-10)
    for key in KEYS:
        u = getattr(pos.derivative, key)
        np.testing.assert_allclose(-4*u[0], u[1], atol=2.e-11)


def test_single_center_fixed_plane_and_translation():
    m = gto.M(atom='He 0 0 0', basis='6-31g', verbose=0)
    mf = scf.RHF(m).run()
    s = motion.kernel(mf, [-.3, .2])
    np.testing.assert_allclose(s.derivative.charge[:2], 0., atol=1.e-12)
    np.testing.assert_allclose(s.derivative.charge[2], -s.reference.density, atol=1.e-12)
    np.testing.assert_allclose(s.dipole, 0., atol=1.e-12)
    r = motion.kernel(mf, [-.3, .2], channel='spin')
    np.testing.assert_allclose(r.derivative.charge, 0., atol=1.e-12)
    assert r.dipole is None


def test_integral_and_normal_mode():
    mf = bench._scalar(molecule('water'), 'HF', False)
    a = np.array([.7, .1, -.25])
    n = a/np.linalg.norm(a)
    z = np.linspace(-14., 14., 1401)
    polar = vibrations.vcd_tensors(mf)['apt']
    modes = vibrations.ir_modes(mf.mol, mf.Hessian().kernel(), polar)
    g = motion.kernel(mf, z, modes['modes'], axis=a)
    np.testing.assert_allclose(g.dipole, modes['polar'] @ n, atol=1.e-9)
    d = g.derivative
    np.testing.assert_allclose(trapezoid(d.charge, z, axis=-1), -d.first_moment, atol=2.e-10)
    np.testing.assert_allclose(trapezoid(d.density, z, axis=-1), 0., atol=2.e-10)


def test_channels():
    m = gto.M(atom='N 0 0 0; H .1 .8 .63; H -.17 -.76 .67', spin=1,
              basis='sto-3g', verbose=0)
    mf = bench._scalar(m, 'HF', False)
    opts = dict(distances=[0., .5, 1.2], bond=(0, 1), directions=m.atom_coords())
    a, b, t, s = [motion.kernel(mf, channel=k, **opts)
                  for k in ('alpha', 'beta', 'total', 'spin')]
    for key in KEYS:
        av, bv, tv, sv = [getattr(row.derivative, key) for row in (a, b, t, s)]
        np.testing.assert_allclose(av+bv, tv, atol=1.e-10)
        np.testing.assert_allclose(av-bv, sv, atol=1.e-10)
    assert abs(s.reference.electrons-1.) < 1.e-12 and s.dipole is None


@pytest.mark.parametrize('model,label,channel', [
    ('HF', 'NH2', 'spin'), ('PBE0', 'water', 'total'), ('PBE0', 'NH2', 'total'),
    ('PCM', 'water', 'total'), ('RI', 'water', 'total'), ('HF', 'LiH', 'total'),
    ('RKB', 'H2+', 'total'), ('RKB', 'HeH', 'total'), ('RKB', 'cart', 'total'),
    ('RKB', 'water', 'total'),
])
def test_relaxed_fd(model, label, channel):
    row = bench.check(label, model, channel=channel, moving=label != 'LiH')
    assert row['electrons'] < 1.e-10
    for name in ('charge', 'density', 'moment', 'dipole', 'large', 'small', 'population'):
        if name in row:
            assert row[name] < (5.e-8 if model == 'RKB' else 3.e-6)
    if model == 'RKB':
        assert row['defect'] < 5.e-11


def test_spinor_sum():
    m = molecule('HeH')
    state = sp.solve(m, light_speed=12., conv_tol_grad=1.e-11)
    t = np.tile([.7, -.6, .5], (m.natm, 1))
    v = np.array([[.1, 0., .5], [.3, -.5, .01]])
    r = motion.spinor(state, [.5], [t, v, -v], bond=(0, 1), fractional=True)
    assert np.max(abs(r.defect)) < 1.e-11
    assert abs(r.small.derivative.electrons[1]) > 1.e-7
    assert np.max(abs(r.total.derivative.electrons)) < 1.e-11
    for k in KEYS:
        a, b, c = [getattr(part.derivative, k) for part in (r.large, r.small, r.total)]
        np.testing.assert_allclose(a+b, c, atol=1.e-13)
        np.testing.assert_allclose(c[0], 0., atol=1.e-10)
        np.testing.assert_allclose(c[1], -c[2], atol=1.e-10)
    fixed = motion.spinor(state, [.5], t)
    np.testing.assert_allclose(fixed.total.dipole, [.5], atol=1.e-10)


@pytest.mark.parametrize('label', native.SYSTEMS)
def test_native(label):
    data = json.loads(native.DATA.read_text())
    row = native.compare(label, data[label])
    assert max(row[k] for k in ('charge', 'density', 'step', 'dipole', 'native')) < 1.e-7
    assert row['apt'] < 1.e-8
    assert max(row['grid'], row['integral']) < 1.e-11


@pytest.mark.parametrize('bad', [
    dict(directions=np.zeros((0, 2, 3))), dict(directions=np.zeros((3, 2))),
    dict(directions=np.ones((2, 3), dtype=complex)), dict(axis=(0., 0., 0.)),
    dict(bond=(0, 1), origin=np.zeros(3)), dict(bond=(1, 1)), dict(bond=(0, -1)),
    dict(bond=(0, 2)), dict(bond=(True, 1)), dict(origin_derivative=np.ones(3)),
    dict(bond=(0, 1), axis_derivative=np.ones((6, 3))), dict(fractional=True),
    dict(axis_derivative=np.full((6, 3), np.nan)), dict(dm1=np.eye(1)),
])
def test_reject(bad):
    m = molecule('HeH')
    with pytest.raises(ValueError):
        motion.project(m, np.eye(m.nao), [.5], **bad)


def test_reject_reference():
    mf = scf.RHF(molecule('water'))
    with pytest.raises(ValueError, match='converge'):
        motion.kernel(mf, [.1])
    mf.kernel()
    with pytest.raises(ValueError, match='channel'):
        motion.kernel(mf, [.1], channel='up')
    with pytest.raises(ValueError, match='grid_response'):
        motion.kernel(mf, [.1], grid_response='none')


@pytest.mark.parametrize('driver', [scf.RHF, scf.UHF, scf.uhf.UHF])
def test_one_electron_core(driver):
    mol = molecule('H2+')
    v = mol.atom_coords()
    mf = driver(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    opts = dict(directions=v, bond=(0, 1), fractional=True)
    a = motion.kernel(mf, [.15, .5], **opts)
    b = motion.kernel(mf, [.15, .5], channel='beta', **opts)
    np.testing.assert_allclose(b.derivative.charge, 0., atol=1.e-14)

    def displaced(t):
        from scipy.linalg import eigh

        p = mol.atom_coords()+t*v
        m = mol.set_geom_(p, unit='Bohr', inplace=False)
        c = eigh(scf.hf.get_hcore(m), m.intor('int1e_ovlp'))[1][:, 0]
        z = np.array([.15, .5])*np.linalg.norm(p[1]-p[0])
        g = cd.project(m, np.outer(c, c), z, axis=p[1]-p[0], origin=p[0])
        return g.charge, g.density

    q, rho = _diff(displaced, .001)
    np.testing.assert_allclose(a.derivative.charge[0], q, atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(a.derivative.density[0], rho, atol=2.e-9, rtol=0.)
