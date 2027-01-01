"""Quasienergy derivatives, derivative integrals and isotropic optical averages."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.dft import gen_grid

from benchmarks import spinor_raman as bench
from electrolites import spinor_raman as sr, vibrations, x2c_spinor as sp
from electrolites import _spinor_eri as eri, _spinor_raman as deriv


@pytest.fixture(scope='module')
def state():
    return sp.solve(bench.system('LiH'), light_speed=12., conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'water', 'cart'])
def test_geometry_and_force(label):
    row = bench.check(label)
    assert max(row['charge'], row['translation']) < 1.e-10
    assert max(row['dipole'], row['static'], row['optical'], row['force']) < 2.e-7
    assert row['curvature'] < 1.e-4


def test_explicit_derivative_kernels(state, monkeypatch):
    sys = state._system
    monkeypatch.setattr(sys, 'block_size', 1)
    m = state.mol
    rng = np.random.default_rng(82)
    z = rng.normal(size=(2, 4*m.nao, 4*m.nao, 2))
    d = z[..., 0]+1j*z[..., 1]
    d += d.conj().swapaxes(-1, -2)
    v = deriv.potential(sys, d, 0, 2000., 0.)
    r = deriv.electric(sys)(0)

    def value(t):
        geom = m.atom_coords()
        geom[0, 1] += t
        mol = m.set_geom_(geom, unit='Bohr', inplace=False)
        j, k = eri.Coulomb(mol, np, 2000.).jk(d)
        with mol.with_common_orig(sys.origin):
            ll = sp._spin_free(np, mol.intor_symmetric('int1e_r'))
            ss = mol.intor('int1e_sprsp').reshape(3, 4, m.nao, m.nao)
        op = eri.matrix(sys.q, ss[:, [3, 0, 1, 2]])
        return j-k, deriv.blocks(ll, np.zeros_like(ll), op)

    step = .0002
    jk, op = [(-a+8*b-8*c+e)/(12*step) for a, b, c, e in
              zip(*(value(i*step) for i in (2, 1, -1, -2)), strict=True)]
    assert_allclose(v[:, 1], jk, atol=1.e-8, rtol=0.)
    assert_allclose(r[1], op, atol=1.e-10, rtol=0.)


def test_subset_terms_and_sign(state):
    full = sr.kernel(state, .08, damping=.005)
    neg = state.raman(-.08, damping=.005, translation=False, atoms=[1, 0])
    part = state.raman(.08, damping=.005, atoms=[0])
    assert part.atoms == (0,)
    assert np.max(abs(full.polarizability.imag)) > 1.e-4
    for key in ('dipole_terms', 'polarizability_terms'):
        for term in ('operators', 'interaction', 'metric', 'nuclear', 'total'):
            x = getattr(getattr(full, key), term)
            assert_allclose(getattr(getattr(part, key), term), x[:1], atol=1.e-10)
            y = getattr(getattr(neg, key), term)
            assert_allclose(y, x[::-1].conj(), atol=1.e-10)
    assert_allclose(full.polarizability, full.polarizability.swapaxes(-1, -2), atol=1.e-9)


def test_zero_modes():
    h = sp.solve(bench.system('H'), light_speed=12.)
    assert h.raman().nullity == 2
    with pytest.raises(ArithmeticError, match='static zero mode'):
        h.raman(.074, damping=.006)


def test_symmetric_static_limit(state):
    m = state.mol
    h = np.eye(3*m.natm)
    r = state.raman()
    ref = vibrations.raman_modes(m, h, r.polarizability.real)
    result = sr.activities(m, h, r.polarizability)
    for k in ['tensor', 'frequency', 'activity', 'depolarization']:
        assert_allclose(result[k], ref[k], atol=1.e-9)
    ir = vibrations.ir_modes(m, h, r.dipole)
    assert ir['ir_intensity'][0] > 0.


def test_orientational_average(state):
    m = state.mol
    rng = np.random.default_rng(35)
    shape = (m.natm, 3, 3, 3)
    da = rng.normal(size=shape)+1j*rng.normal(size=shape)
    h = np.eye(3*m.natm)
    res = sr.activities(m, h, da)
    # Lebedev directions. At each incoming vector average over an orthonormal
    # pair of transverse analyzer axes by using the transverse projector.
    grid = gen_grid.MakeAngularGrid(26)
    u, w = grid[:, :3], grid[:, 3]
    v = np.einsum('mij,qj->mqi', res['tensor'], u)
    parallel = np.einsum('mqi,qi->mq', v, u)
    other = v-parallel[:, :, None]*u
    assert_allclose(45.*abs(parallel)**2@w, res['parallel'], atol=1.e-12)
    assert_allclose(22.5*np.sum(abs(other)**2, axis=2)@w, res['crossed'], atol=1.e-12)
    skew = sr.activities(m, h, da-da.swapaxes(-2, -1))
    assert_allclose(skew['parallel'], 0., atol=1.e-14)
    assert np.all(np.isinf(skew['depolarization']))


@pytest.mark.parametrize('kwargs', [dict(atoms=[]), dict(atoms=[0, 0]), dict(frequency=[.2]),
                                    dict(damping=-.1), dict(translation=1)])
def test_validation(state, kwargs):
    with pytest.raises((ValueError, TypeError)):
        state.raman(**kwargs)


def test_budget(state):
    with pytest.raises(MemoryError):
        state.raman(max_memory=.1)
