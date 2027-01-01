"""Thermodynamic and native controls for angular magnetometry."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp

from benchmarks.aniso_torque import DATA, compare
from benchmarks.aniso_zeeman import model, replay
from electrolites.aniso import GE, KB_CM, MUB_CM, SpinOrbitModel
from electrolites.aniso_torque import J_MOL, rotation, vectors

X, Y, Z = np.eye(3)


def doublet(g=(3.3, 1.5, 4.7)):
    spin = .5*np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    return SpinOrbitModel([0., 0.], spin, (np.array(g)-GE)[:, None, None]*spin)


def test_anisotropic_doublet_exact_finite_field():
    gx, gy = 3.3, 1.5
    theta = np.linspace(-np.pi, np.pi, 25)
    b = np.array([[2.1], [0.], [-2.1]])
    temperature = 4.3
    r = rotation(doublet(), temperature, b, theta, axis=Z, start=2*X)
    tau, k = r.about(Z)
    c, s = np.cos(theta), np.sin(theta)
    g = np.hypot(gx*c, gy*s)
    gp = (gy**2-gx**2)*s*c/g
    gpp = ((gy**2-gx**2)*(c*c-s*s)-gp*gp)/g
    scale = MUB_CM*b/(2*KB_CM*temperature)
    f = np.tanh(scale*g)
    assert_allclose(r.moment_mu_b[..., 0], .5*gx**2*c*f/g, atol=2.e-14)
    assert_allclose(r.moment_mu_b[..., 1], .5*gy**2*s*f/g, atol=2.e-14)
    assert_allclose(r.moment_mu_b[..., 2], 0., atol=2.e-14)
    assert_allclose(tau, -.5*J_MOL*b*gp*f, atol=2.e-14)
    assert_allclose(k, -.5*J_MOL*b*(gpp*f+scale*(1-f*f)*gp**2), atol=3.e-14)
    assert_allclose(r.longitudinal_mu_b, .5*g*f, atol=2.e-14)
    assert_allclose(r.torque_j_mol[:, :13], r.torque_j_mol[:, 12:], atol=3.e-14)
    assert_allclose(tau[0], tau[2], atol=2.e-14)
    assert_allclose(k[0], k[2], atol=3.e-14)


def test_isotropic_and_parallel_rotations():
    n = np.array([1., -2., -4.])
    r = rotation(doublet((2., 2., 2.)), [3., 7.], 1.3, [1., 2.], start=X, axis=n)
    assert_allclose(r.curvature_tensor_j_mol, 0., atol=2.e-14)
    assert_allclose(r.torque_j_mol, 0., atol=2.e-14)
    r = rotation(doublet(), 2., -1.4, [0., 2.], start=n, axis=-n)
    assert_allclose(r.about(n), 0., atol=2.e-14)
    assert np.linalg.norm(r.torque_j_mol) > 1.
    assert_allclose(r.torque_j_mol[0], r.torque_j_mol[1], atol=2.e-14)


@pytest.mark.parametrize('zj', [0., -.17])
def test_conical_mean_field_and_rotation_covariance(zj):
    m = doublet()
    n = np.array([2., 1., -3.])
    a = np.array([1., 3., -2.])
    theta = .32
    h = .0005
    vals = theta+h*np.arange(-2, 3)
    r = rotation(m, 3.2, 2.5, vals, axis=a, start=n, zj=zj)
    f, (tau, k) = r.free_energy_j_mol, r.about(a)
    w = np.array([1, -8, 0, 8, -1])/(12*h)
    assert_allclose(tau[2], w @ f, atol=2.e-8)
    assert_allclose(k[2], w @ tau, atol=2.e-8)
    assert_allclose(k[2], np.array([-1, 16, -30, 16, -1]) @ f/(12*h**2), atol=2.e-6)
    rot = Rotation.from_rotvec([.17, .35, -.1]).as_matrix()
    other = rotation(m.rotated(rot), 3.2, 2.5, vals, axis=rot @ a, start=rot @ n, zj=zj)
    assert_allclose(other.moment_mu_b, r.moment_mu_b @ rot.T, atol=2.e-11)
    assert_allclose(other.torque_j_mol, r.torque_j_mol @ rot.T, atol=2.e-11)
    assert_allclose(other.curvature_tensor_j_mol, rot @ r.curvature_tensor_j_mol @ rot.T,
                    atol=2.e-10)
    assert_allclose(other.about(-rot @ a), (-tau, k), atol=2.e-10)
    assert_allclose(np.sum(r.direction*r.transverse_mu_b, axis=-1), 0., atol=2.e-14)


def test_crystal_free_energy_from_eigenvalues_only():
    m = model(replay()[0]['cobalt'])
    a, start = np.array([.6, 0., .8]), np.array([-1., 2., 2.])/3
    t, b = 11.7, 5.6
    theta, h = .241, .004
    r = rotation(m, t, b, theta, start=start, axis=a)
    tau, k = r.about(a)
    f = []
    for angle in theta+h*np.arange(-2, 3):
        field = b*Rotation.from_rotvec(angle*a).apply(start)
        f.append(-KB_CM*t*logsumexp(-m.levels(field)/(KB_CM*t))*J_MOL/MUB_CM)
    assert_allclose(f[2], r.free_energy_j_mol, atol=1.e-9)
    assert_allclose(tau, np.array([1, -8, 0, 8, -1]) @ f/(12*h), atol=2.e-7)
    assert_allclose(k, np.array([-1, 16, -30, 16, -1]) @ f/(12*h*h), atol=2.e-5)


def test_native_directions_and_counts():
    saved = json.loads(DATA.read_text())
    cases = saved['cases']
    assert cases['fixed']['input'] == cases['example']['input'].replace('MVEC_z 0.00', 'MVEC_z 1.00')
    assert cases['combined']['mvec'] == cases['direction']['mvec']
    assert cases['zero']['fields'][0] == 1.e-4
    for name, n in [('rotation', 55), ('combined', 13), ('cut', 13), ('zero', 13), ('cobalt', 13)]:
        row = cases[name]
        assert_array_equal(row['angles'], np.linspace(0., 360., n+1))
        ang = np.radians(row['angles'])[:, None]+np.radians([0., 32.625, 25.])
        dirs = rotation(doublet(), 3., 1., ang, axis=[X, -Y, Z], start=[Y, X, X]).direction
        assert_allclose(row['scan'], dirs, atol=5.1e-11, rtol=0.)
    result = dict(compare(saved))
    assert sum(x.get('count', 0) for x in result.values()) == 10080
    assert sum(x.get('mvec', 0) for x in result.values()) == 1080
    for name, x in result.items():
        if 'torque' in x:
            assert x['torque'] < 5.e-4 and x['excess'] < 1.3e-5, name
        if 'mvec' in x:
            assert x['weighted'] < 5.2e-6 and x['total'] < 1.5e-6, name
            assert x['moment'] > 3., name
    assert result['cut']['full_torque_diff'] > .5


@pytest.mark.parametrize('options', [dict(angle=[1.+1j]), dict(angle=np.nan),
                                     dict(axis=[0, 0, 0]), dict(axis=[0, 1]),
                                     dict(start=[[0., 0., 0.], X]), dict(start='xyz'),
                                     dict(temperature=0.), dict(field=np.inf)])
def test_bad_inputs(options):
    kw = dict(axis=Z, start=X, field=1., temperature=1., angle=0.)
    kw.update(options)
    kw['angles'] = kw.pop('angle')
    with pytest.raises(ValueError):
        rotation(doublet(), **kw)
    with pytest.raises(ValueError):
        vectors(doublet(), 1., 1., [0., 0., 0.])


@pytest.mark.parametrize('points', [23, 48])
def test_extrema_and_torque_fourier_series(points):
    from electrolites.aniso_torque import angular_analysis

    start_phase = .245
    start = [np.cos(start_phase), np.sin(start_phase), 0.]
    r = angular_analysis(doublet(), 4.5, 2.4, axis=Z, start=start, points=points)
    assert not r.flat
    assert_allclose(r.easy_angles, np.pi*np.array([1., 2.])-start_phase, atol=2.e-11)
    assert_allclose(r.hard_angles, np.pi*np.array([.5, 1.5])-start_phase, atol=2.e-11)
    phase = np.outer(r.angles, np.arange(len(r.torque_sin_j_mol)))
    reconstructed = np.cos(phase) @ r.torque_cos_j_mol+np.sin(phase) @ r.torque_sin_j_mol
    assert_allclose(reconstructed, r.scan.torque_j_mol @ Z, atol=2.e-13)
    assert_allclose(r.torque_cos_j_mol[2]/r.torque_sin_j_mol[2], np.tan(2*start_phase),
                    atol=2.e-11)
    if points % 2 == 0:
        assert_allclose(r.torque_sin_j_mol[1::2], 0., atol=1.e-14)


def test_flat_and_boundary_extrema():
    from electrolites.aniso_torque import angular_analysis

    r = angular_analysis(doublet((2., 2., 2.)), 4.5, 2.4, axis=Z, start=X, points=12)
    assert r.flat and r.easy_angles.size == r.hard_angles.size == 0
    r = angular_analysis(doublet(), 4.5, 2.4, axis=Z, start=X, points=12)
    assert_allclose(np.sort(np.cos(r.easy_angles)), [-1., 1.], atol=1.e-13)
    with pytest.raises(ValueError):
        angular_analysis(doublet(), 4.5, 2.4, axis=Z, start=X, points=2)
