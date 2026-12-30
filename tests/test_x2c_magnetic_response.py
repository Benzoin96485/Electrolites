"""Check both orders, the negative branch and the Coulomb spin derivative."""
import numpy as np
import pytest
import scipy.linalg as la
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import x2c_coulomb as ref, x2c_magnetic_response as bench
from electrolites import _x2c_odd as odd, efg_hfc, x2c_mean_field as mm
from electrolites import x2c_magnetic_response as resp


@pytest.mark.parametrize('number', range(len(bench.CASES)))
def test_complex_finite_field(number):
    name, k, electric = bench.CASES[number]
    row = bench.probe(bench.tiny(name), site=k, electric=electric)
    assert row['one'] < 8.e-9 and row['two'] < 8.e-9
    assert row['residual'] < 1.e-12 and row['reciprocity'] < 1.e-12
    if name == 'finite':
        assert row['fine'] < .27*row['coarse']
        assert max(row['one'], row['two']) < 1.e-10
        assert row['negative'] > 1.e-4


def test_signed_single_electron_sum():
    # The physical one-electron energy has no antisymmetrized
    # Coulomb term. The occupied Fock self-interaction cancels only
    # after including the induced exchange of the virtual rotations.
    mol = bench.tiny('one')
    n, c = mol.nao, 7.
    rkb = ref.RKB(mol, c, uncontract=False)
    state = mm.solve(mol, light_speed=c, conv_tol_grad=1.e-11)
    out = resp.analyze(state)
    e, u = la.eigh(rkb.h4, rkb.metric)
    o = u[:, n]
    sel = np.arange(2*n) != n
    v, den = u[:, sel], e[n]-e[sel]
    z = 2*mol.intor('int1e_spnucsp')[:3]/(2*c)**2
    hso = v[n:].T @ z @ o[n:]
    assert_allclose(out['A_orb_2e'], 0., atol=3.e-10)
    for k in out['atoms']:
        with mol.with_rinv_at_nucleus(k):
            j = -.5*mol.intor('int1e_prinvxp')
        m = v[:n].T @ j @ o[n:]+v[n:].T @ j @ o[:n]
        signed = 2.*(hso/den) @ m.T
        factor = efg_hfc._hyperfine_site(mol, k, None)[2]
        assert_allclose(out['A_orb'][k]/factor, signed, atol=2.e-11, rtol=1.e-8)
    assert np.max(abs(out['A_orb_negative'])) > 1.e-5


def test_skew_density_hessian():
    mol, c = bench.tiny('finite'), 10.
    r = ref.RKB(mol, c, uncontract=False)
    state = mm.solve(mol, light_speed=c)
    scale = np.diag(np.repeat([1., 2.*c], mol.nao))
    for s, v, o, delta, _ in odd._orbitals(state):
        h = odd._hessian(state._system, v, o, delta)
        assert_allclose(h, h.T, atol=1.e-13)
        x = np.random.default_rng(895+s).normal(size=(v.shape[1], o.shape[1]))
        vv, oo = scale@v, scale@o
        a = vv @ x @ oo.T
        k = np.einsum('ijkl,jk->il', r.g4, a-a.T)
        assert_allclose(h @ x.ravel(), delta*x.ravel()-(vv.T@k@oo).ravel(), atol=5.e-12)


def test_rotation_origin_and_components():
    r = np.array([[.36, -.48, .8], [.8, .60, 0.], [-.48, .64, .60]])
    mol = bench.tiny('finite')
    shift = np.array([.2, -.7, .8])
    other = mol.set_geom_(mol.atom_coords() @ r.T + shift, unit='Bohr', inplace=False)
    field = ref.DIRECTION*.03
    x = mm.solve(mol, light_speed=12., field=field, conv_tol_grad=1.e-10)
    y = mm.solve(other, light_speed=12., field=r @ field, origin=shift+.37,
                 conv_tol_grad=1.e-10)
    a, b = resp.analyze(x), resp.analyze(y)
    for k in ('A_spin', 'A_orb_1e', 'A_orb_2e', 'A_orb_positive', 'A_orb_negative', 'A_model'):
        assert_allclose(a[k], r.T@b[k]@r, atol=3.e-7, rtol=1.e-9)
    assert_allclose(a['A_orb_positive']+a['A_orb_negative'], a['A_orb'], atol=1.e-12)
    assert_allclose(a['A_model'], a['A_spin']+a['A_orb'], atol=1.e-12)
    assert_allclose(a['A_iso'], np.trace(a['A_model'], axis1=1, axis2=2)/3)
    assert a['scaled_rcond'] > .01 and a['backend'] == 'cpu'
    assert_allclose(a['A_spin'], [row['A'] for row in x.hfc()])
    no_two = resp.analyze(x, [2, 0], two_electron=False)
    assert_allclose(no_two['A_orb'], a['A_orb_1e'][[2, 0]])
    assert_allclose(no_two['A_orb_2e'], 0.)
    assert not no_two['two_electron']


def test_partitioning_magnetic_model_and_isotope():
    x = mm.solve(bench.tiny('finite'), light_speed=8.)
    a = resp.analyze(x, [1, 0], magnetization=3., g_factors={0: 1.})
    b = resp.analyze(x, [0], magnetization=3., g_factors={0: -2.})
    assert a['magnetization_zeta'].tolist() == [3., 3.]
    for k in ('A_model', 'A_orb_1e', 'A_orb_2e'):
        assert_allclose(-2*a[k][1], b[k][0])
    assert_allclose(a['A_spin'], [row['A'] for row in
                                 x.hfc([1, 0], magnetization=3., g_factors={0: 1.})])
    blocks = [(k, k+1, lo, hi) for k, (lo, hi) in enumerate(zip(
              x.mol.ao_loc_nr()[:-1], x.mol.ao_loc_nr()[1:]))]
    full = [(0, x.mol.nbas, 0, x.mol.nao)]
    assert_allclose(resp._spin_orbit(x, blocks), resp._spin_orbit(x, full), atol=1.e-13)


def test_angular_momentum_quenched_and_no_beta():
    h = gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)
    a = resp.analyze(mm.solve(h))
    assert_allclose(a['A_orb'], 0., atol=1.e-12)
    assert_allclose(a['A_spin'][0], np.eye(3)*a['A_iso'][0], atol=1.e-12)


def test_guards():
    with pytest.raises(TypeError, match='x2c_mean_field'):
        resp.analyze(None)
    with pytest.raises(ValueError, match='positive spin'):
        resp.analyze(mm.solve(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)))
    x = mm.solve(bench.tiny('point'))
    with pytest.raises(TypeError, match='boolean'):
        resp.analyze(x, two_electron=0)
    with pytest.raises(ValueError, match='nucleus'):
        resp.analyze(x, [])
    with pytest.raises(ValueError, match='g factor'):
        resp.analyze(x, g_factors={0: np.nan})
    with pytest.raises(ValueError, match='magnetization'):
        resp.analyze(x, magnetization=0.)
    with pytest.raises(MemoryError):
        resp.analyze(x, max_memory=.01)
    with pytest.raises(ArithmeticError, match='singular'):
        odd._solve(np.zeros((3, 3)), np.ones(3), np.ones((3, 1)))
    x.mol.set_geom_(x.mol.atom_coords()*.99, unit='Bohr', inplace=True)
    with pytest.raises(ValueError, match='changed'):
        resp.analyze(x)
