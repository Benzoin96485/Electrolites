"""Determinant, projected magnetic matrices and one-electron controls."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from pyscf.data import nist

from benchmarks import spinor_doublet as ref
from electrolites import x2c_spinor as sp, spinor_doublet as sd


@pytest.fixture(scope='module')
def odd():
    return sp.solve(ref.trimer(), light_speed=12.)


@pytest.mark.parametrize('z', [1, 10, 30, 54])
def test_relativistic_ground_state(z):
    data = ref.hydrogenic(z, 58, 1.e14)
    assert data['e_error'] < 6.e-7
    assert data['g_error'] < 2.e-10
    assert data['h_rel'] < 1.1e-6


@pytest.mark.parametrize('exponent', ['point', 4.7])
def test_explicit_determinants(exponent):
    data = ref.determinants(exponent=exponent)
    assert data['count'] == 220
    assert max(data['h']+[data['zeeman']]) < 1.e-12


def test_adjugate_of_odd_skew_overlap():
    rng = np.random.default_rng(720)
    for k in (1, 3, 5, 7):
        u = rng.standard_normal((k, k))+1j*rng.standard_normal((k, k))
        a = .3*(u-u.T)
        ref = np.array([[(-1)**(i+j)*np.linalg.det(np.delete(np.delete(a, j, 0), i, 1))
                         for j in range(k)] for i in range(k)])
        direct, s = sd._adjugate(a)
        assert s[-1] < 1.e-13
        assert_allclose(direct, ref, atol=2.e-13, rtol=0.)
    # With at least three unmatched occupied orbitals a one-body
    # perturbation cannot couple the two determinants.
    a = np.eye(12, dtype=complex)[:, :3]
    d, s = sd._densities(a, np.eye(12))
    assert_allclose(s, 0.)
    assert_allclose(d[0, 1], 0.)


def test_occupied_unitary_and_pair_phase(odd):
    rng = np.random.default_rng(22)
    c = odd.mo_coeff.copy()
    u = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    c[:, :3] = c[:, :3]@u
    a = sd.project(odd, frame='g')
    b = sd.project(replace(odd, mo_coeff=c), frame='g')
    assert_allclose(a.g, a.g.T, atol=1.e-12)
    assert_allclose(a.g, b.g, atol=1.e-12)
    assert_allclose(a.spin, b.spin, atol=1.e-12)
    for x, y in zip(a.hyperfine, b.hyperfine, strict=True):
        assert_allclose(x.A, y.A, rtol=0., atol=2.e-10)
    assert_allclose(a.zeeman[:, 0, 1]*np.linalg.det(u).conj()**2, b.zeeman[:, 0, 1],
                    rtol=0., atol=1.e-12)


def test_pseudospin_and_nuclear_scaling(odd):
    x = sd.project(odd, [1, 0], g_factors={'H': -2., 1: 3.})
    y = sd.project(odd, [1, 0], g_factors={'H': 1.}, frame='spin')
    p = sd.project(odd, [1], frame='pair')
    assert_allclose(x.G, p.G, atol=2.e-13)
    assert_allclose(y.spin, y.spin.T, atol=2.e-13)
    assert_allclose(np.linalg.det(y.rotation), 1.)
    assert_allclose(p.rotation, np.eye(3))
    for a, b, gn in zip(x.hyperfine, y.hyperfine, [3., -2.], strict=True):
        assert a.g_n == gn
        assert_allclose(x.g@a.A, gn*y.g@b.A, rtol=0., atol=1.e-10)
        assert_allclose(a.principal_magnitudes, abs(gn)*b.principal_magnitudes)
    assert_allclose(x.operator(sd._metric(odd._system)), 3.*np.eye(2), atol=1.e-13)
    assert_allclose(x.operator(sd._zeeman(odd._system, x.origin)), x.zeeman, atol=1.e-14)


def test_zeeman_levels_and_thermal_response(odd):
    p = sd.project(odd, [])
    assert not p.hyperfine
    field = np.array([.21, 1.27, -.84])
    g = p.effective_g(field)
    r = p.magnetic_response(3.2, field)
    gap = nist.BOHR_MAGNETON*g*np.linalg.norm(field)
    assert_allclose(r.levels_eh, np.array([-.5, .5])*gap/nist.HARTREE2J, atol=1.e-14)
    moment = .5*g*np.tanh(gap/(2*nist.BOLTZMANN*3.2))
    assert_allclose(field@r.moment_mu_b/np.linalg.norm(field), moment, atol=1.e-13)
    zero = p.magnetic_response(3.2)
    assert_allclose(zero.moment_mu_b, 0., atol=1.e-13)
    fac = .1*nist.AVOGADRO*nist.BOHR_MAGNETON**2/(4*nist.BOLTZMANN*3.2)
    assert_allclose(zero.susceptibility_cm3_mol, fac*p.G, atol=2.e-12)


def test_dirac_vs_occupied_spinor():
    m = ref.molecule('one')
    for cart in (False, True):
        m.cart = cart
        m.build(False, False)
        kw = dict(light_speed=12.)
        y = sd.one_electron(m, balance='rkb', gauge='common', **kw)
        x = sp.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-10, **kw)
        z = sd.project(x)
        assert_allclose(y.energy, z.energy, rtol=0., atol=1.e-11)
        assert_allclose(y.g, z.g, atol=3.e-10, rtol=0.)
        for a, b in zip(y.hyperfine, z.hyperfine, strict=True):
            assert_allclose(a.A, b.A, atol=2.e-7, rtol=0.)


def test_finite_magnetization_and_rank_guard():
    m = gto.M(atom='H 0 0 0', spin=1, basis='cc-pvdz', verbose=0)
    m.set_nuc_mod(0, 15.)
    x = sd.one_electron(m)
    y = sd.one_electron(m, magnetization=15.)
    z = sd.one_electron(m, magnetization='point')
    assert_allclose(x.hyperfine[0].A, y.hyperfine[0].A, atol=2.e-11)
    assert x.hyperfine[0].A[0, 0] < z.hyperfine[0].A[0, 0]
    assert_allclose(x.g, z.g, atol=1.e-12)
    with pytest.raises(ValueError, match='isolated'):
        sd.one_electron(m, pair=m.nao-1)
    with pytest.raises(ValueError, match='singular'):
        sd._align(np.diag([1., 1., 0.]))
    u = np.diag([1., 2., -3.])
    assert_allclose(u@sd._align(u), np.diag([-1., -2., -3.]))


def test_gauge_translation_and_finite_field():
    r = ref.origin_check()
    assert max(b['translated'] for b in r.values()) < 2.e-11
    for balance in ('rmb', 'rkb'):
        assert r[balance+'-common']['shifted'] > 1.e-4
    row = ref.grid_check(grid=(70, 434))
    assert max(row['G'], row['mixed']) < 1.e-7


def test_guards(odd):
    with pytest.raises(ValueError, match='odd'):
        sd.project(sp.solve(ref.molecule('pair')))
    with pytest.raises(ValueError, match='one electron'):
        sd.one_electron(odd.mol)
    with pytest.raises(TypeError):
        sd.project(odd._system)
    for opts in (dict(pair=False), dict(pair=1.5), dict(pair=100),
                 dict(origin=np.zeros(3)), dict(gauge='other'), dict(balance='other')):
        with pytest.raises(ValueError):
            sd.one_electron(ref.molecule('one'), **opts)
    for opts in (dict(atoms=[-1]), dict(atoms=[0, 0]), dict(frame='x'),
                 dict(g_factors={0: np.nan}), dict(magnetization=0.)):
        with pytest.raises(ValueError):
            sd.project(odd, **opts)
    p = sd.project(odd)
    with pytest.raises(ValueError):
        p.effective_g([0., 0., 0.])
    with pytest.raises(ValueError):
        p.operator(np.zeros((1, 1)))
