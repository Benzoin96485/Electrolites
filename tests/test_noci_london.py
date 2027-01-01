"""Independent AO, determinant and metric checks for the NOCI Zeeman response."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
import scipy.linalg as la

from benchmarks import noci_london as ref, spinor_london as spherical
from electrolites import _noci_magnetic as mag, spinor_noci as ci, x2c_spinor as sp


ROT = [[0., np.pi/2., 0.], [-np.pi/2., 0., 0.]]
OPTS = dict(gauge='london', balance='rmb')


@pytest.fixture(scope='module')
def state():
    return sp.solve(spherical.system('h3'), light_speed=12.)


@pytest.mark.parametrize('balance', ['rkb', 'rmb'])
@pytest.mark.parametrize('gauge', ['london', 'common'])
def test_full_pencil(gauge, balance):
    row = ref.check(gauge=gauge, balance=balance)
    assert row['rank'] == 6
    assert row['energy'] < 2.e-13
    assert row['ground'] < 2.e-11
    assert row['maximum'] < 2.e-11
    assert row['finite'] < 2.e-9


def test_multiple_zero_singular_values():
    # Orthogonal configurations differing by up to three spinors.
    row = ref.check(exact=True)
    assert row['rank'] == 20
    assert row['maximum'] < 2.e-12
    assert row['finite'] < 2.e-10


@pytest.mark.parametrize('s', [[.15], [.03], [.95, .51, .11], [.5, .1, .099],
                               [.33, .04, 1.e-10], [.9, 0., 0.],
                               [.91, .37, .088, .023, .017], [.71, .08, 0., 0., 0.]])
def test_overlap_response(state, s):
    """Compare d(H-eS)/dW for arbitrary complex orbital overlaps."""
    system = state._system
    m = system.mol
    r = np.asarray(s)
    n = len(s)
    rng = np.random.default_rng(5480)

    def random(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    v = system.ao@la.qr(random(system.ao.shape))[0]
    a = v[:, :n]
    b = a*r+v[:, n:2*n]*np.sqrt(1.-r*r)
    h = random((n, n))
    perturb = random((len(v), len(v)))
    energy = -1.33
    w = mag._metric_response(system, a, b, r, h, energy)
    target = np.trace(w@perturb)

    u = np.vstack(m.sph2spinor_coeff())
    t = la.block_diag(u, u).conj().T
    left, right = t@a, t@b
    raw, _ = spherical._eri(m, False, False)
    g = np.einsum('ijkl,ip,jq,kr,lt->pqrt', raw, left.conj(), right, left.conj(), right, optimize=True)
    x = a.conj().T@perturb@b

    def diff(step):
        def value(tau):
            return spherical._expand(np.diag(r)+tau*x, h, g, energy)
        return (value(step)-value(-step))/(2.*step)

    assert_allclose(target, (4.*diff(.0001)-diff(.0002))/3., atol=2.e-10, rtol=1.e-11)


def test_root_covariance_and_pair_api(state):
    y = ci.solve(state, rotations=ROT)
    z = y.zeeman(**OPTS)
    assert_allclose(z, z.conj().transpose(0, 2, 1), rtol=0., atol=2.e-12)
    for i in range(y.rank//2):
        x = y.doublet(i, frame='pair', **OPTS)
        assert_allclose(x.zeeman, z[:, 2*i:2*i+2, 2*i:2*i+2], atol=2.e-12, rtol=0.)
        assert_allclose(x.zeeman.trace(axis1=1, axis2=2), 0., atol=2.e-12, rtol=0.)
    u = la.block_diag(*([np.array([[1.j, 1.], [-1., -1.j]])/np.sqrt(2.)]*(y.rank//2)))
    rotated = replace(y, coefficients=y.coefficients@u)
    assert_allclose(rotated.zeeman(**OPTS), u.conj().T@z@u, atol=5.e-12, rtol=0.)
    a, b = [v.magnetic_response(22., [.7, -.04, .11], **OPTS) for v in (y, rotated)]
    assert_allclose(a.moment_mu_b, b.moment_mu_b, rtol=0., atol=1.e-10)
    assert_allclose(a.susceptibility_cm3_mol, b.susceptibility_cm3_mol, atol=1.e-10, rtol=0.)


def test_translation_truncation_and_redundancy(state):
    opts = dict(rotations=ROT)
    x = ci.solve(state, **opts)
    y = ci.solve(state, [state], **opts)
    assert x.rank == y.rank == 6
    assert_allclose(x.doublet(**OPTS).g, y.doublet(**OPTS).g, rtol=0., atol=1.e-11)
    m = state.mol
    moved = m.set_geom_(m.atom_coords()+[1.2, -2.1, .2], unit='Bohr', inplace=False)
    other = sp.solve(moved, light_speed=12.)
    z = replace(x, _system=other._system)
    assert_allclose(x.zeeman(**OPTS), z.zeeman(**OPTS), rtol=0., atol=1.e-11)
    low = x.rediagonalize(.1)
    assert low.rank == 2
    assert_allclose(low.zeeman(**OPTS), ref.reference(low)[0], rtol=0., atol=2.e-11)


def test_one_electron(state):
    m = state.mol.copy()
    m.charge = 2
    x = ci.solve(sp.solve(m, light_speed=12.), rotations=ROT, projector='core')
    assert_allclose(x.zeeman(**OPTS), ref.reference(x)[0], atol=1.e-10, rtol=0.)


def test_guards(state, monkeypatch):
    y = ci.solve(state, rotations=ROT)
    with pytest.raises(ValueError, match='common origin'):
        y.doublet(origin=[1., 2., 3.], **OPTS)
    for option in ({'gauge': 'bad'}, {'balance': 'bad'}):
        with pytest.raises(ValueError, match='rmb'):
            y.zeeman(**option)
    for fields in (dict(field=[.02, .01, .02]), dict(qfield=[0., .001, 0., 0., .001, 0.])):
        other = sp.solve(state.mol, light_speed=12., **fields)
        a = ci.solve(other)
        with pytest.raises(NotImplementedError, match='zero electric'):
            a.zeeman(**OPTS)
        with pytest.raises(ValueError, match='incompatible'):
            ci.solve(state, [other])
    monkeypatch.setattr(y._system, 'max_memory', y._system.g.workspace_mb)
    with pytest.raises(MemoryError, match='transition densities'):
        y.zeeman(**OPTS)
