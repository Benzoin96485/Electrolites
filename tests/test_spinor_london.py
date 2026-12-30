"""Independent magnetic-basis checks for nonorthogonal Dirac determinants."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
import scipy.linalg as la

from benchmarks import spinor_london as ref
from electrolites import spinor_doublet as sd, x2c_spinor as sp
from electrolites import _spinor_magnetic as mag


@pytest.fixture(scope='module')
def state():
    return sp.solve(ref.trimer(True), light_speed=12.)


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('balance', ['rkb', 'rmb'])
def test_spherical_spinor_permutations(gauge, balance):
    row = ref.check('li', gauge=gauge, balance=balance)
    assert row['energy'] < 2.e-12
    assert row['maximum'] < 4.e-11
    assert row['transition'] < 1.e-12


@pytest.mark.parametrize('gauge', ['common', 'london'])
def test_field_in_real_space(gauge):
    row = ref.grid_check(gauge=gauge, grid=(75, 434))
    assert row['energy'] < 1.e-7
    assert row['maximum'] < 1.e-7
    assert row['eri'] < 1.e-9


@pytest.mark.parametrize('s', [[.8, .2], [.04, .0], [0., 0.],
                               [.92, .2, .9, .12], [.5, .099, 1.e-13, 0.],
                               [.4, 0., 0., 0.]])
def test_singular_metric_response(s):
    # Arbitrary, independent orbital sets. Extra zero overlaps eliminate
    # some, but not necessarily all, third cofactors. Exercise both sides
    # of the weak-pair fast path without relying on Kramers symmetry.
    m = ref.trimer()
    system = sp.solve(m, light_speed=12.)._system
    s = np.asarray(s)
    n = len(s)+1
    rng = np.random.default_rng(315)

    def random(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)

    v = system.ao@np.linalg.qr(random(system.ao.shape))[0]
    a = v[:, :n]
    r = np.r_[s, 0.]
    b = a*r+v[:, n:2*n]*np.sqrt(1.-r*r)
    h = random((n, n))
    perturb = random((len(v), len(v)))
    energy = -1.33
    w, _, _ = mag._cross(system, a, b, s, h, energy)
    target = np.trace(w@perturb)

    u = np.vstack(m.sph2spinor_coeff())
    t = la.block_diag(u, u).conj().T
    left, right = t@a, t@b
    raw, _ = ref._eri(m, False, False)
    g = np.einsum('ijkl,ip,jq,kr,lt->pqrt', raw, left.conj(), right, left.conj(), right, optimize=True)
    x = a.conj().T@perturb@b

    def diff(step):
        def energy_at(tau):
            return ref._expand(np.diag(r)+tau*x, h, g, energy)
        return (energy_at(step)-energy_at(-step))/(2.*step)

    assert_allclose(target, (4.*diff(.0001)-diff(.0002))/3., atol=1.e-10, rtol=1.e-11)


def test_phase_and_translation(state):
    rng = np.random.default_rng(342)
    c = state.mo_coeff.copy()
    u = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    c[:, :3] = c[:, :3]@u
    m = state.mol
    moved = m.set_geom_(m.atom_coords()+[1.8, -1.1, .2], unit='Bohr', inplace=False)
    opts = dict(gauge='london', balance='rmb')
    a = sd.project(state, **opts)
    b = sd.project(replace(state, mo_coeff=c), **opts)
    assert_allclose(a.g, b.g, rtol=0., atol=2.e-13)
    assert_allclose(a.zeeman[:, 0, 1]*np.linalg.det(u).conj()**2,
                    b.zeeman[:, 0, 1], rtol=0., atol=1.e-13)
    other = sp.solve(moved, light_speed=12.)
    translated = sd.project(replace(state, _system=other._system), **opts)
    assert_allclose(a.zeeman, translated.zeeman, rtol=0., atol=2.e-13)
    assert_allclose(a.spin, b.spin, rtol=0., atol=1.e-13)
    assert_allclose(a.hyperfine[0].A, b.hyperfine[0].A, rtol=0., atol=2.e-10)


def test_one_electron_and_guards(state):
    m = state.mol.copy()
    m.charge = 2
    x = sp.solve(m, light_speed=12., conv_tol=1.e-13, conv_tol_grad=1.e-12)
    opts = dict(gauge='london', balance='rmb')
    a = sd.project(x, **opts)
    b = sd.one_electron(m, light_speed=12., **opts)
    assert_allclose(a.G, b.G, rtol=0., atol=1.e-11)
    with pytest.raises(ValueError, match='common origin'):
        sd.project(state, origin=[1., 2., 3.], **opts)
    for option in ({'gauge': 'bad'}, {'balance': 'bad'}):
        with pytest.raises(ValueError, match='rmb'):
            sd.project(state, **option)
    x = sp.solve(ref.trimer(), field=(.01, .02, 0.), light_speed=12.)
    with pytest.raises(NotImplementedError, match='zero electric'):
        sd.project(x, **opts)
