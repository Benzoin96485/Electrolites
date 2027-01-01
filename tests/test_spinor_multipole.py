"""Scalar-potential moments, time-dependent fields and spinor charge partitions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import spinor_multipole as bench
from benchmarks.spinor_hessian import molecule
from electrolites import multipole as mp, spinor_multipole as sm, x2c_spinor as sp


@pytest.fixture(scope='module')
def water():
    return sp.solve(molecule('water'), light_speed=12., field=(.003, -.002, .001),
                    conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'cart', 'H2+'])
def test_cross_derivatives(label):
    r = bench.check(label)
    assert max(r[k] for k in ('field_energy', 'susceptibility', 'mixed', 'even_density',
                              'gradient', 'hessian', 'dipole')) < 6.e-8
    if label != 'H2+':
        assert r['density'] < 6.e-8
    assert r['asymmetry'] < 1.e-10


def _translation(d):
    # One extra homogeneous coordinate accounts for the molecular charge.
    t = np.eye(10)
    t[1:4, 0] = -d
    for r, (a, b) in enumerate(zip(mp._I, mp._J, strict=True), 4):
        t[r, 0] = d[a]*d[b]
        t[r, a+1] -= d[b]
        t[r, b+1] -= d[a]
    return t


@pytest.mark.parametrize('negative', [True, False])
def test_change_origin(water, negative):
    s = sp.solve(molecule('HeH'), light_speed=12., conv_tol_grad=1.e-11)
    d = np.array([.4, -.33, .75])
    t = _translation(d)
    u = t[1:, 1:]
    for state in (s, water):
        opts = dict(damping=.003, negative=negative, density=True)
        a = state.multipole([0., .08, -.08], **opts)
        b = state.multipole([0., .08, -.08], origin=d, **opts)
        assert_allclose(b.moments, (t@np.r_[state.mol.charge, a.moments])[1:], atol=5.e-13)
        assert_allclose(b.matrix, u @ a.matrix @ u.T, rtol=1.e-11, atol=1.e-11)
        assert_allclose(b.rkb_density, np.einsum('xy,nyij->nxij', u, a.rkb_density), atol=5.e-11)
        assert_allclose(b.matrix[0].imag, 0., atol=1.e-12)
        assert_allclose(b.matrix[1], b.matrix[2].conj(), atol=1.e-11)
        assert_allclose(b.matrix, b.matrix.swapaxes(-1, -2), atol=1.e-10)
        linear = state.response([0., .08, -.08], origin=d, **opts)
        assert_allclose(b.dipole_dipole, linear.alpha, atol=5.e-13)
        assert_allclose(b.rkb_density[:, :3], linear.rkb_density, atol=5.e-13)


def test_quadrupole_conventions(water):
    a = water.multipole(.05, origin=(.1, .2, .3))
    assert a.rkb_density is None
    b = sm.moments(water, origin=a.origin)
    for k in ('dipole', 'quadrupole', 'traceless_quadrupole'):
        assert_allclose(getattr(a, k), b[k], atol=1.e-13)
    assert_allclose(a.dipole, water.dipole(origin=a.origin), atol=1.e-13)
    for k, v in mp._response_blocks(a.matrix).items():
        assert_allclose(getattr(a, k), v, atol=5.e-13)
    assert_allclose(a.traceless_quadrupole[:3].sum(), 0., atol=1.e-13)
    assert_allclose(a.traceless_quadrupole_quadrupole[:, :3].sum(axis=1), 0., atol=1.e-12)


def test_translated_quadratic_field():
    m = molecule('HeH')
    f = np.array([.002, -.003, .001])
    q = np.arange(-2., 4.)*.0003
    d = np.array([.4, -.1, .25])
    a = sp.solve(m, qfield=q, field=f, light_speed=12., conv_tol_grad=1.e-11)
    u = a._system.field_gradient
    b = sp.solve(m, qfield=q, field=f+u@d, origin=d, light_speed=12., conv_tol_grad=1.e-11)
    # The polynomial in the second frame is offset by a constant.
    assert_allclose(b.e_tot-a.e_tot, m.charge*(f@d+.5*d@u@d), atol=1.e-12)
    assert_allclose(b.gradient(), a.gradient(), atol=1.e-10)
    assert_allclose(a.gradient().sum(0), -m.charge*f-u@a.dipole(), atol=1.e-11)
    h = a.hessian(components=True)
    assert_allclose(h.total.sum(axis=0), -np.einsum('ik,ajk->aij', u, h.response.dipole), atol=1.e-10)
    assert_allclose(h.total[1, 1], a.hessian([1])[0, 0], atol=1.e-11)
    assert_allclose(b.hessian(), h.total, atol=1.e-10)


@pytest.mark.parametrize('z', [0., .071, .05j])
def test_nonrelativistic(z):
    m = molecule('water')
    mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-11)
    ref = mp.polarizability(mf, z, tol=1.e-11)
    rows = []
    for c in (80., 160., 320.):
        x = sp.solve(m, light_speed=c, conv_tol_grad=5.e-10)
        rows.append(x.multipole(z.real, damping=z.imag).matrix)
    limit = (rows[0]-20*rows[1]+64*rows[2])/45
    for k, v in mp._response_blocks(limit).items():
        assert_allclose(v, ref[k], rtol=2.e-7, atol=3.e-7)


def test_no_positive_complement():
    m = gto.M(atom='He', basis='sto-3g', verbose=0)
    a = sp.solve(m).multipole(negative=False, density=True)
    assert a.dimension == 0 and a.matrix.shape == (9, 9)
    assert_allclose(a.matrix, 0.)
    assert_allclose(a.rkb_density, 0.)


def test_spherical_grid():
    r = bench.grid_check('water', level=3)
    assert r['spherical_moments'] < 1.e-11
    assert r['spherical_derivatives'] < 1.e-11
    assert r['response_error'] < 1.e-5
    assert r['model'] == 'orca7'


def test_atomic_translation(water):
    d = np.array([.5, -.33, .22])
    t = _translation(d)
    kw = dict(level=1, damping=.005, frequency=[0., .04], proatoms='spherical_hf')
    a = sm.atomic(water, block_size=1280, **kw)
    b = sm.atomic(water, block_size=2999, origin=d, **kw)
    assert a['proatoms'] == b['proatoms'] == 'spherical_hf'

    def stack(r):
        return (np.concatenate((r['charges'][:, None], r['dipole'], r['quadrupole']), axis=1),
                np.concatenate((r['charge_response'][:, :, None, :], r['response']), axis=2))

    u, v = stack(a)
    x, y = stack(b)
    assert y.shape == (2, 3, 10, 9)
    assert_allclose(x, u@t.T, atol=1.e-11)
    assert_allclose(y, t@v@t[1:, 1:].T, atol=2.e-10)
    assert_allclose(a['response'].sum(axis=1)-a['analytic'], a['response_error'], atol=1.e-13)


def test_guard(water):
    for key in ('density', 'negative'):
        with pytest.raises(TypeError):
            water.multipole(**{key: 1})
    for value in ([-1, 1], [0.]*5+[np.nan]):
        with pytest.raises(ValueError):
            sp.solve(water.mol, qfield=value)
    with pytest.raises(NotImplementedError, match='real'):
        sp.solve(water.mol, qfield=[1j]*6)
    with pytest.raises(MemoryError):
        water.multipole(max_memory=.02)
    with pytest.raises(MemoryError, match='quadratic potential'):
        sp.solve(water.mol, qfield=[1.e-4]*6, max_memory=.001)
    with pytest.raises(ValueError):
        water.multipole(damping=-.1)
    with pytest.raises(ValueError):
        sm.atomic(water, block_size=0)
    with pytest.raises(TypeError):
        sm.moments(None)
    with pytest.raises(NotImplementedError):
        sm.atomic(sp.solve(molecule('cart')))
    with pytest.raises(ValueError):
        sm.atomic(water, proatoms='x')
