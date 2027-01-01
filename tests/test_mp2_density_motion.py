"""Stationary MP2 density responses and independent energy controls."""
import json

import numpy as np
import pytest
from pyscf import dft, scf

from benchmarks import mp2_density_motion as bench
from benchmarks import mp2_density_motion_orca as native
from benchmarks.mp2_vcd import solve
from benchmarks.spinor_hessian import _diff, molecule
from electrolites import displacement_motion as motion
from electrolites import mp2_density_motion as md
from electrolites import mp2_hyper_raman, mp2_vcd

Z = np.array([-1., 0., .3, 1., 1.3])
AXIS = np.array([-.39, .41, .15])
AXIS /= np.linalg.norm(AXIS)


@pytest.mark.parametrize('label,frozen', [('HeH', 0), ('cart', 0), ('water', 0), ('LiH', 1),
                                          ('water', 1)])
def test_moments(label, frozen):
    mf = solve(molecule(label))
    opts = dict(frozen=frozen, axis=AXIS)
    m = md.kernel(mf, Z, **opts)
    e = md.electric(mf, Z, order=3, **opts)
    tensors = mp2_hyper_raman.electric(mf, frozen=frozen)
    apt = mp2_vcd.tensors(mf, frozen=frozen)['apt']
    np.testing.assert_allclose(m.dipole, apt.reshape(-1, 3) @ AXIS, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(m.derivative.electrons, 0., atol=1.e-11)
    np.testing.assert_allclose(m.reference.charge, e.reference.charge, atol=1.e-11)
    for i, (tensor, profile) in enumerate(zip(('alpha', 'beta', 'gamma'),
                                             (e.first, e.second, e.third)), 1):
        expected = np.tensordot(AXIS, tensors[tensor], axes=1)
        np.testing.assert_allclose(getattr(e, tensor), expected, rtol=1.e-10, atol=1.e-9)
        assert profile.charge.shape == (3,)*i+(len(Z),)
        np.testing.assert_allclose(profile.electrons, 0., atol=2.e-9)


@pytest.mark.parametrize('corr', [True, False])
def test_directional_ao_density(corr):
    mol = molecule('water')
    xyz = mol.atom_coords()
    v = np.random.default_rng(5).normal(size=xyz.shape)
    mf = solve(mol)
    opts = dict(frozen=1, correlation_only=corr)
    r = md.nuclear(mf, [v, v*1.e-8, v*(-3.), 0*v], **opts)
    s = md.nuclear(mf, **opts)
    assert r.residual < 1.e-10
    np.testing.assert_allclose(r.derivative[0], np.einsum('a,aij->ij', v.ravel(), s.derivative),
                               atol=1.e-10)
    for i, factor in enumerate([1., 1.e-8, -3., 0.]):
        np.testing.assert_allclose(r.derivative[i], r.derivative[0]*factor, atol=1.e-14)

    def shifted(t):
        m = mol.set_geom_(xyz+t*v, unit='Bohr', inplace=False)
        a = md.nuclear(solve(m), v*0., **opts)
        return a.density, a.project(Z, bond=(0, 1), fractional=True).reference.charge

    dm, q = _diff(shifted, .0005)
    np.testing.assert_allclose(r.derivative[0], dm, atol=1.e-7, rtol=0.)
    p = r.project(Z, bond=(0, 1), fractional=True)
    np.testing.assert_allclose(p.derivative.charge[0], q, atol=1.e-7, rtol=0.)
    m = r.project([.3], axis=AXIS)
    assert m.derivative.charge.shape == (4, 1)


def test_hf_partition():
    mol = molecule('LiH')
    mf = solve(mol)
    t = np.tile([.19, -.4, .63], (mol.natm, 1))
    v = mol.atom_coords()
    kw = dict(directions=[v, t], bond=(0, 1), fractional=True)
    hf = motion.kernel(mf, Z, **kw)
    for frozen in [0, 1]:
        all_e = md.kernel(mf, Z, frozen=frozen, **kw)
        corr = md.kernel(mf, Z, frozen=frozen, correlation_only=True, **kw)
        np.testing.assert_allclose(all_e.dipole-corr.dipole, hf.dipole, atol=1.e-9)
        for k in ('charge', 'density', 'first_moment', 'electrons'):
            a, b, c = [getattr(r.derivative, k) for r in (all_e, corr, hf)]
            np.testing.assert_allclose(a-b, c, atol=1.e-9)
            np.testing.assert_allclose(b[1], 0., atol=1.e-11)
        assert abs(corr.reference.electrons) < 1.e-11


@pytest.mark.parametrize('corr', [False, True])
def test_orders(corr):
    mf = solve(molecule('water'))
    opts = dict(frozen=1, correlation_only=corr, axis=AXIS)
    a, b, c = [md.electric(mf, [.3], order=i, **opts) for i in (1, 2, 3)]
    assert a.second is a.third is a.beta is a.gamma is b.third is b.gamma is None
    np.testing.assert_allclose(a.first.density, c.first.density, atol=1.e-10)
    np.testing.assert_allclose(b.second.charge, c.second.charge, atol=1.e-10)
    np.testing.assert_allclose(c.third.charge.swapaxes(0, 2), c.third.charge, atol=1.e-10)
    shift = np.array([.1, -.2, .3])
    d = md.electric(mf, [.3-shift @ AXIS], origin=shift, order=3, **opts)
    for k in ('first', 'second', 'third'):
        np.testing.assert_allclose(getattr(c, k).charge, getattr(d, k).charge, atol=1.e-10)
        np.testing.assert_allclose(getattr(c, k).first_moment,
                                   getattr(d, k).first_moment, atol=1.e-10)


@pytest.mark.parametrize('label,frozen,h', [('water', 1, .004), ('HeH', 0, .004),
                                            ('LiH', 1, .0015), ('cart', 0, .004)])
def test_total_energy_mixed_differences(label, frozen, h):
    r = bench.check(label, frozen, field_step=h)
    for key in ('total', 'correlation'):
        assert r[key]['static'] < 1.e-8
        assert r[key]['motion'] < 1.e-7
        assert r[key]['first'] < 1.e-7
        assert r[key]['second'] < 1.e-4
        assert r[key]['third'] < .01


@pytest.mark.parametrize('label', native.CASES)
def test_native(label):
    data = json.loads(native.DATA.read_text())
    r = native.compare(label, data[label])
    assert r['static'] < 1.e-9 and r['unrelaxed'] > 1.e-3
    assert r['motion']['small'] < 1.e-7
    assert r['first']['large'] < 2.e-8
    assert r['second']['large'] < 3.e-5
    assert r['third']['large'] < .003


@pytest.mark.parametrize('order', [0, 4, 1.1, True])
def test_bad_order(order):
    with pytest.raises(ValueError, match='order'):
        md.electric(None, Z, order=order)


def test_reject_bad_references():
    m = molecule('water')
    with pytest.raises(ValueError):
        md.nuclear(scf.RHF(m))
    with pytest.raises(NotImplementedError):
        md.electric(dft.RKS(m, xc='PBE').run(), Z)
    mf = solve(m)
    with pytest.raises(ValueError, match='frozen'):
        md.kernel(mf, Z, frozen=m.nelectron//2)
    with pytest.raises(ValueError, match='correlation_only'):
        md.nuclear(mf, correlation_only='yes')
    with pytest.raises(ValueError):
        md.nuclear(mf, np.nan*m.atom_coords())
    mf.max_memory = .0001
    with pytest.raises(MemoryError):
        md.nuclear(mf)
