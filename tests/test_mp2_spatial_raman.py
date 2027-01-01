"""Spatial Raman tensors, symmetries and native mixed perturbations."""
import json

import numpy as np
import pytest

from benchmarks import mp2_spatial_raman as bench
from benchmarks import mp2_spatial_raman_orca as native
from benchmarks.mp2_vcd import solve
from benchmarks.spinor_hessian import molecule
from electrolites import mp2_hyper_raman as hr
from electrolites import mp2_raman as ar
from electrolites import mp2_spatial_raman as mr

CUTS = [.3, .5, .75, -.2, 1.1]
POL = np.array([.13, -.6, .21])


@pytest.mark.parametrize('label,core', [('water', 1), ('HeH', 0), ('LiH', 1), ('cart', 0)])
def test_projection(label, core):
    m = molecule(label)
    mf = solve(m)
    v = np.random.default_rng(712).normal(size=(2, m.natm, 3))
    n = np.array([-.6, .8, 0.])
    a = ar.tensors(mf, frozen=core)['derivative']
    b = hr.tensors(mf, frozen=core)['derivative']
    p = mr.kernel(mf, CUTS, v, axis=n, frozen=core, order=2)
    assert p.first.derivative.charge.shape == (2, 3, 5)
    assert p.second.derivative.density.shape == (2, 3, 3, 5)
    assert p.first.reference.density.shape == (3, 5)
    assert p.second.reference.first_moment.shape == (3, 3)
    assert p.first.residual < 1.e-9
    for response in (p.first, p.second):
        assert np.max(abs(response.derivative.electrons)) < 2.e-9
    np.testing.assert_allclose(p.alpha_derivative, np.einsum('vax,axij,i->vj', v, a, n),
                               atol=2.e-9, rtol=0.)
    np.testing.assert_allclose(p.beta_derivative, np.einsum('vax,axijk,i->vjk', v, b, n),
                               atol=2.e-9, rtol=0.)


@pytest.mark.parametrize('corr', [True, False])
def test_orientation_and_scale(corr):
    m = molecule('water')
    mf = solve(m)
    v = np.random.default_rng(70).normal(size=(m.natm, 3))
    directions = [v, -2*v, 0*v, 1.e-7*v]
    kw = dict(frozen=1, correlation_only=corr, bond=(0, 1), fractional=True)
    r = mr.kernel(mf, CUTS, directions, order=2, **kw)
    s = mr.kernel(mf, CUTS, v, order=2, polarization=POL, **kw)
    t = mr.kernel(mf, CUTS, v, polarization=-POL, **kw)
    assert t.second is t.beta_derivative is None
    np.testing.assert_allclose(t.alpha_derivative, -s.alpha_derivative, atol=1.e-10)
    for j, name in enumerate(('first', 'second'), 1):
        full, directed = getattr(r, name), getattr(s, name)
        for k in ('charge', 'density', 'first_moment'):
            x, y = [getattr(p.derivative, k) for p in (full, directed)]
            u = x[0]
            for _ in range(j):
                u = np.tensordot(POL, u, axes=1)
            np.testing.assert_allclose(u, y[0], atol=1.e-10)
            np.testing.assert_allclose(x[1], -2*x[0], atol=1.e-10)
            np.testing.assert_allclose(x[2], 0., atol=1.e-11)
            np.testing.assert_allclose(x[3], 1.e-7*x[0], atol=1.e-15)


def test_rigid_motion_and_field_axes():
    # The surface follows the molecule but the field components are in the lab.
    m = molecule('water')
    mf = solve(m)
    t = np.tile([.2, .3, -.1], (m.natm, 1))
    w = np.array([.3, -.5, .1])
    rotation = np.cross(w, m.atom_coords())
    gen = np.cross(w, np.eye(3)).T
    r = mr.kernel(mf, CUTS, [t, rotation], bond=(0, 1), fractional=True, order=2)
    for k in ('charge', 'density', 'first_moment'):
        a, b = [getattr(q.reference, k) for q in (r.first, r.second)]
        da, db = [getattr(q.derivative, k) for q in (r.first, r.second)]
        np.testing.assert_allclose(da[0], 0., atol=1.e-10)
        np.testing.assert_allclose(db[0], 0., atol=1.e-10)
        np.testing.assert_allclose(da[1], gen @ a, atol=1.e-9)
        expected = np.einsum('ik,kj...->ij...', gen, b)+np.einsum('jk,ik...->ij...', gen, b)
        np.testing.assert_allclose(db[1], expected, atol=1.e-9)


def test_cartesian_order_and_zero_block():
    m = molecule('HeH')
    mf = solve(m)
    v = m.atom_coords()
    a = mr.kernel(mf, [0.], polarization=POL)
    b = mr.kernel(mf, [0.], v, polarization=POL)
    np.testing.assert_allclose(a.alpha_derivative @ v.ravel(), b.alpha_derivative[0], atol=1.e-10)
    r = mr.kernel(mf, [0.], 0*v, polarization=POL, order=2)
    np.testing.assert_allclose(r.beta_derivative, 0., atol=1.e-15)


@pytest.mark.parametrize('label,core,corr', [('water', 0, False), ('water', 1, True),
                                            ('HeH', 0, False), ('LiH', 1, False),
                                            ('cart', 0, True)])
def test_reoptimized_profiles(label, core, corr):
    r = bench.check(label, core, corr=corr)
    assert max(r['first'].values()) < 3.e-8
    assert max(r['second'].values()) < 2.e-7


@pytest.mark.parametrize('label,core', [('water', 1), ('HeH', 0)])
def test_displaced_energy_only(label, core):
    r = bench.energy(label, core)
    assert r['energies'] == 168
    for tag in ('total', 'correlation'):
        assert r[tag]['first']['error'] < 3.e-6
        assert r[tag]['second']['error'] < 2.e-3


@pytest.mark.parametrize('key', native.study.CASES)
def test_orca(key):
    data = json.loads(native.DATA.read_text())
    r = native.compare(key, data[key])
    assert r['first']['large'] < 1.e-5
    assert r['second']['large'] < .005
    assert r['second']['trace'] < 1.e-9


@pytest.mark.parametrize('kw', [dict(order=0), dict(order=3), dict(order=True),
                                dict(polarization=np.zeros(3)), dict(polarization=[1., 2.]),
                                dict(correlation_only=1), dict(bond=(0, 0))])
def test_bad(kw):
    mf = solve(molecule('water'))
    with pytest.raises(ValueError):
        mr.kernel(mf, CUTS, **kw)
