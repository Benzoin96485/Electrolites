"""Finite nuclear probes for electric and magnetic derivatives of the MP2 energy."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto

from benchmarks.mp2_gaussian_moments import check, mp2_ssc, ri, system
from benchmarks.mp2_ri_motion import _diff, direction
from electrolites import mp2_density_motion, mp2_efg, nuclear_isotopes as ni


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'ss'])
@pytest.mark.parametrize('label,frozen', [('water', 1), ('peroxide', 2), ('cart', 0)])
def test_grid_energies(model, label, frozen):
    row = check(model, label, frozen)
    assert row['V_el'] < 3.e-8
    assert row['rho0'] < 3.e-8
    assert row['dV_el'] < 5.e-7
    assert row['drho0'] < 5.e-7
    for term in ('fc', 'sd', 'fc_sd', 'pso', 'dso'):
        assert row[term+'_scf'] < 2.e-6
        assert row[term+'_corr'] < 1.e-7
    if label == 'water':
        assert abs(row['ab_corr_value']) > 1.e-4
        assert abs(row['ba_corr_value']) > 1.e-4


@pytest.mark.parametrize('label', ['water', 'cart'])
@pytest.mark.parametrize('zeta', [.1, 3., 100., 1.e8])
def test_gaussian_contact(label, zeta):
    m = system(label)
    a = gto.fakemol_for_charges(m.atom_coords(), zeta)
    a.cart = m.cart
    overlap = df.incore.aux_e2(m, a, intor='int3c1e')
    mf = ri.solve(m, method='exact')
    dm = mp2_density_motion.nuclear(mf, 0.*direction(m))
    sites = mp2_efg.from_density(dm, probe=zeta)
    for k, row in enumerate(sites):
        fc, xx, yy, zz, *_ = mp2_ssc._spin_operators(m, k, zeta)
        assert_allclose(fc, 4*np.pi/3*overlap[:, :, k], atol=1.e-10, rtol=0)
        assert_allclose(xx+yy+zz, 0., atol=1.e-10)
        assert_allclose(row['rho0'], np.vdot(overlap[:, :, k], dm.density), atol=1.e-10, rtol=0)


@pytest.mark.parametrize('method', ['exact', 'j', 'jk'])
def test_charge_and_modes(method):
    m = system('water')
    m.set_nuc_mod(0, 18.)
    m.set_nuc_mod(2, 2.)
    mf = ri.solve(m, method=method)
    opt = dict(frozen=1, auxbasis=ri.PAIR if method != 'exact' else None)
    v = direction(m)
    density = mp2_density_motion.nuclear(mf, v, **opt)
    sites = mp2_efg.from_density(density, probe='charge')
    models = {0: 18., 2: 2.}
    alt = mp2_efg.gradients(mf, directions=v, probe=models, **opt)
    assert [s['probe_exponent'] for s in sites] == [18., 0., 2.]

    def displaced(t):
        other = m.copy()
        other.set_geom_(m.atom_coords()+t*v, unit='Bohr')
        for k, z in models.items():
            other.set_nuc_mod(k, z)
        ref = ri.solve(other, method=method, seed=mf.make_rdm1())
        data = mp2_efg.kernel(ref, probe='charge', **opt)
        return np.stack([s['V'] for s in data]), np.array([s['rho0'] for s in data])

    dv, dc = _diff(displaced, .001)
    for k, (a, b) in enumerate(zip(sites, alt, strict=True)):
        for key in ('V', 'rho0', 'dV', 'drho0'):
            assert_allclose(a[key], b[key], atol=1.e-11)
        assert_allclose(a['dV'][0], dv[k], atol=2.e-7, rtol=0)
        assert_allclose(a['drho0'][0], dc[k], atol=2.e-7, rtol=0)
    x = mp2_efg.modes(mf, np.eye(3*m.natm), probe='charge', **opt)
    y = mp2_efg.gradients(mf, probe=models, **opt)
    for k, r in enumerate(y):
        assert_allclose(x['sites'][k]['dV'], np.einsum('nax,axij->nij', x['modes'], r['dV']),
                        atol=1.e-9, rtol=0)
        assert_allclose(r['dV'].sum(axis=0), 0., atol=1.e-8)
    pair = [(0, 1), (1, 0), (1, 2), (2, 0)]
    a = mp2_ssc.kernel(mf, pair, magnetization='charge', **opt)
    b = mp2_ssc.kernel(mf, pair, magnetization=models, g_factors={1: ni.lookup('H', 2)}, **opt)
    assert_allclose(a['magnetization_exponents'], [18., 0., 2.])
    for key, value in a['K'].items():
        assert_allclose(value, b['K'][key], atol=1.e-10, rtol=0)
        assert_allclose(value[0], value[1].T, atol=1.e-10, rtol=0)
    assert_allclose(a['K_iso']['fc_sd'], 0., atol=1.e-11)


def test_point_limit_and_environment():
    m = system('water')
    mf = ri.solve(m, method='jk')
    opt = dict(frozen=1, auxbasis=ri.PAIR)
    reference = mp2_ssc.kernel(mf, **opt)
    sites = mp2_efg.gradients(mf, **opt)
    with m.with_rinv_zeta(.7), m.with_rinv_origin([1., -1., .3]):
        env = m._env.copy()
        for model in ('charge', 'point', 1.e15):
            actual = mp2_ssc.kernel(mf, magnetization=model, **opt)
            for key, value in reference['K'].items():
                assert_allclose(value, actual['K'][key], atol=1.e-8, rtol=0)
            test = mp2_efg.gradients(mf, probe=model, **opt)
            for a, b in zip(test, sites, strict=True):
                for key in ('V', 'dV', 'rho0', 'drho0'):
                    assert_allclose(a[key], b[key], atol=1.e-9, rtol=0)
            assert np.array_equal(m._env, env)


def test_validation():
    mf = ri.solve(system('water'), method='exact')
    for model in ('other', False, -1., 0., 1.+1.j, np.inf, np.nan, [1.], {3: 'point'},
                  {True: .3}, {-1: 1.}, {2: 'other'}, {0: 0.}):
        with pytest.raises(ValueError, match='probe'):
            mp2_efg.kernel(mf, [0], probe=model)
        with pytest.raises(ValueError, match='magnetization'):
            mp2_ssc.kernel(mf, [(0, 1)], magnetization=model)
