"""MP2 EFG and contact properties, displacements and quadrupole observables."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import mp2_efg_orca as native
from benchmarks.mp2_efg import MODELS, _diff, check, direction, mp2_efg, ri, system
from electrolites import efg_hfc, mp2_density_motion, mp2_magnetic, nuclear_isotopes as ni


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('label,frozen', [('water', 1), ('water', 0),
                                          ('peroxide', 2), ('cart', 0)])
def test_energies(model, label, frozen):
    out = check(model, label, frozen)
    assert out['V_el'] < 1.e-7
    assert out['V_nuc'] < 1.e-10
    assert out['rho0'] < 1.e-7
    assert out['dV_el'] < 1.e-6
    assert out['dV_nuc'] < 2.e-8
    assert out['drho0'] < 1.e-6


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'ss'])
def test_displacements_and_axes(model):
    method, auxbasis, os, ss = MODELS[model]
    m = system('water')
    mf = ri.solve(m, method=method)
    v = direction(m)
    kw = dict(frozen=1, auxbasis=auxbasis, c_os=os, c_ss=ss)
    a = mp2_efg.gradients(mf, **kw)
    probes = [2, 0, 1]
    b = mp2_efg.gradients(mf, probes, directions=[v, -2*v, 0.*v], **kw)
    assert [x['atom'] for x in b] == probes
    keys = ('V', 'V_el', 'V_nuc', 'principal', 'eta', 'rho0', 'C_Q_MHz')

    def moved(t):
        n = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        y = mp2_efg.kernel(ri.solve(n, method=method, seed=mf.make_rdm1()), **kw)
        return tuple(np.asarray([r[k] for r in y]) for k in keys)

    slope = dict(zip(keys, _diff(moved, .0005), strict=True))
    for x in b:
        i = x['atom']
        assert x['response_residual'] < 1.e-9
        for k in keys:
            assert_allclose(x[k], a[i][k], atol=1.e-10, rtol=0)
            grad = a[i]['d'+k]
            assert_allclose(grad.sum(axis=0), 0., atol=2.e-8, rtol=0)
            z = np.einsum('ax...,ax->...', grad, v)
            assert_allclose(x['d'+k], np.stack((z, -2*z, 0.*z)), atol=2.e-8, rtol=0)
            assert_allclose(z, slope[k][i], atol=1.e-6, rtol=0)
        assert_allclose(x['dVzz'], x['dprincipal'][:, 2], atol=1.e-12)
        for k in ('dV', 'dV_el', 'dV_nuc'):
            assert_allclose(np.trace(x[k], axis1=1, axis2=2), 0., atol=1.e-10)
            assert_allclose(x[k], x[k].swapaxes(1, 2), atol=1.e-10)
        raw = x['dM_basis']+x['dM_probe']+x['dM_orbital']
        assert_allclose(x['drho0'], -np.trace(raw, axis1=1, axis2=2)/(4*np.pi), atol=1.e-10)


def test_basis_and_probe_motion():
    m = system('water')
    mf = ri.solve(m, method='jk')
    v = direction(m)
    density = mp2_density_motion.nuclear(mf, v, frozen=1, auxbasis=ri.PAIR)
    d = density.density
    site = 0
    row, = mp2_efg.from_density(density, [site])

    def fixed(mol, point):
        with mol.with_rinv_origin(point):
            a = mol.intor('int1e_ipiprinv', 9)+mol.intor('int1e_iprinvip', 9)
        value = np.einsum('xij,ij->x', a, d).reshape(3, 3)
        return value+value.T

    def moved(t):
        n = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        return fixed(n, m.atom_coord(site)), fixed(m, n.atom_coord(site))

    basis, probe = _diff(moved, .0001)
    for key, expected in [('dM_basis', basis), ('dM_probe', probe)]:
        assert_allclose(row[key][0], expected, atol=2.e-7, rtol=0)
        assert np.max(abs(expected)) > .1


def test_rotation_and_hf_limit():
    m = system('peroxide')
    mf = ri.solve(m, method='exact')
    w = np.array([[0., -.7, .2], [.7, 0., -.3], [-.2, .3, 0.]])
    mode = m.atom_coords() @ w
    coupled = mp2_efg.gradients(mf, directions=mode, frozen=2, auxbasis=ri.PAIR)
    static = mp2_magnetic.efg(mf, tol=1.e-12, frozen=2, auxbasis=ri.PAIR)
    for x, y in zip(coupled, static, strict=True):
        for k in ('V', 'V_el', 'rho0', 'eta'):
            assert_allclose(x[k], y[k], atol=1.e-8, rtol=0)
        for k in ('V', 'V_el', 'V_nuc'):
            assert_allclose(x['d'+k][0], x[k] @ w-w @ x[k], atol=2.e-8, rtol=0)
        assert_allclose(x['drho0'], 0., atol=2.e-8)
    a = mp2_efg.gradients(mf, c_os=0., c_ss=0.)
    b = efg_hfc.efg_grad(mf, tol=1.e-11)
    for x, y in zip(a, b, strict=True):
        for k in ('dV', 'dV_el', 'dV_nuc', 'drho0'):
            assert_allclose(x[k], y[k], atol=2.e-8, rtol=0)


def test_modes_and_isotopes():
    mf = ri.solve(system('water'), method='j')
    kw = dict(atoms=[0, 1], frozen=1, c_os=1.3, c_ss=0., auxbasis=ri.PAIR)
    quad = {0: ni.lookup('O', 17), 1: ni.lookup('H', 1)}
    x = mp2_efg.modes(mf, quad_moments=quad, **kw)
    a, b = x['sites']
    assert a['Q'] < 0.
    assert b['dC_Q_MHz'] is b['C_Q_MHz'] is None
    y = mp2_efg.modes(mf, x['hessian'], mass=x['mass'], quad_moments={0: -a['Q']}, **kw)
    assert_allclose(x['frequency'], y['frequency'], atol=1.e-8, rtol=0)
    assert_allclose(a['dC_Q_MHz'], -y['sites'][0]['dC_Q_MHz'], atol=1.e-9, rtol=0)
    cart = mp2_efg.gradients(mf, **kw)[0]
    assert_allclose(a['dV'], np.einsum('max,axij->mij', x['modes'], cart['dV']),
                    atol=1.e-9, rtol=0)


def test_axial_and_invalid_inputs():
    mf = ri.solve(system('cart'), method='exact')
    for x in mp2_efg.gradients(mf):
        assert x['deta'] is x['dprincipal'] is None
        assert np.isfinite(x['dVzz']).all()
    for fn in (mp2_efg.kernel, mp2_efg.gradients):
        assert fn(mf, []) == []
        for bad in ([-1], [True], [1.2], [2]):
            with pytest.raises(ValueError, match='indices'):
                fn(mf, bad)
        with pytest.raises(ValueError, match='quadrupole'):
            fn(mf, quad_moments={1: np.inf})
        with pytest.raises(ValueError, match='isotope'):
            fn(mf, quad_moments={1: ni.lookup('O', 17)})
    with pytest.raises(ValueError, match='full'):
        mp2_efg.from_density(mp2_density_motion.nuclear(mf, correlation_only=True))


def test_displaced_native_water():
    data = json.loads(native.DATA.read_text())
    assert len(data) == 35
    for row in native.compare(data).values():
        assert row['V'] < 2.e-9
        assert row['dV'] < 2.e-8
        assert row['rho0'] < 5.e-8
        assert row['drho0'] < 2.e-7
        assert row['step_V'] > 7.e-5
        assert row['step_rho0'] > 3.e-5
        assert 9.e-6 < row['C_Q_MHz'] < 1.15e-5
        assert row['dC_Q_MHz'] < 1.5e-4
        assert 234.96498 < row['implied_min'] <= row['implied_max'] < 234.96502
        assert row['native_factor'] <= 5.01e-7
        assert row['same_factor'] < 4.e-9
        assert row['same_factor_slope'] < 5.e-8
