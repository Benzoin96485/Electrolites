"""Quadratic spinor response, independent density inversion and field checks."""
import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import spinor_quadratic as bench
from electrolites import x2c_spinor as sp


@pytest.fixture(scope='module')
def state():
    return sp.solve(bench.molecule('HeH'), light_speed=12., conv_tol_grad=1.e-11)


@pytest.mark.parametrize('label', ['HeH', 'LiH', 'H', 'water'])
@pytest.mark.parametrize('negative', [True, False])
def test_liouvillian(label, negative):
    e = bench.check(label, negative=negative)
    assert max(e['residual'], e['idempotency']) < 1.e-10
    assert e['beta'] < 2.e-8
    assert e['density'] < 3.e-8
    if negative and label != 'H':
        assert max(e['static'], e['optical']) < 2.e-6
        assert max(e['static_dm'], e['optical_dm']) < 1.e-5


@pytest.mark.parametrize('negative', [True, False])
def test_signed_inputs_and_metric(state, negative):
    f, g = (.08, -.13), (.005, .011)

    def solve(f, g):
        return state.quadratic(f, damping=g, density=True, negative=negative)

    a = solve(f, g)
    b = solve(f[::-1], g[::-1])
    c = solve(-np.asarray(f), g)
    assert_allclose(a.z, (.08+.005j, -.13+.011j))
    assert_allclose(a.beta, b.beta.swapaxes(1, 2), atol=1.e-10)
    assert_allclose(a.rkb_density, b.rkb_density.swapaxes(0, 1), atol=1.e-10)
    assert_allclose(a.beta, c.beta.conj(), atol=1.e-10)
    assert_allclose(a.rkb_density, c.rkb_density.conj().swapaxes(-2, -1), atol=1.e-10)
    inv = np.linalg.inv(state._system.ao)
    s = inv.T@inv
    d = state.rkb_density
    d1, d2 = [state.response(t, damping=w, density=True, negative=negative).rkb_density
              for t, w in zip(f, g, strict=True)]
    u = a.rkb_density
    assert_allclose(np.einsum('...ij,ji->...', u, s), 0., atol=1.e-11)
    assert_allclose(d@s@u+u@s@d+d1[:, None]@s@d2+d2@s@d1[:, None], u, atol=1.e-11)


def test_static_and_sum_frequency(state):
    static = state.quadratic()
    assert static.rkb_density is None
    assert_allclose(static.beta.imag, 0., atol=1.e-11)
    for indices in itertools.permutations(range(3)):
        assert_allclose(static.beta, static.beta.transpose(indices), atol=1.e-10)
    a = state.quadratic((.05, .05))
    b = state.quadratic((-.10, .05), origin=[3., .2, -2.])
    assert_allclose(a.beta, a.beta.swapaxes(1, 2), atol=1.e-10)
    assert_allclose(a.beta, b.beta.swapaxes(0, 1), atol=1.e-10)
    assert np.max(abs(a.beta-static.beta)) > .01


def test_inversion_and_empty_complement():
    from pyscf import gto
    h = sp.solve(bench.molecule('H'), light_speed=12.)
    r = h.quadratic()
    assert r.nullity == (2, 2, 2)
    assert_allclose(r.beta, 0., atol=1.e-10)
    s = sp.solve(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    q = s.quadratic(negative=False, density=True)
    assert q.dimension == 0 and not np.any(q.beta)
    assert q.rkb_density.shape == (3, 3, 4, 4)
    assert not np.any(q.rkb_density)


@pytest.mark.parametrize('kw', [dict(frequency=.2), dict(frequency=[.01, .02j]),
                                dict(frequency=[0., np.inf]), dict(damping=[.1]),
                                dict(damping=[.2, -.1]), dict(damping=np.nan),
                                dict(damping=True), dict(negative=2), dict(density=1)])
def test_bad_options(state, kw):
    with pytest.raises((ValueError, TypeError)):
        state.quadratic(**kw)


def test_memory(state):
    with pytest.raises(MemoryError):
        state.quadratic(max_memory=.1)


@pytest.mark.parametrize('frequency', [0., 9400/219474.6313632])
def test_rhf_extrapolation(frequency):
    from pyscf import scf
    from benchmarks.spinor_quadratic_rhf import quadratic
    m = bench.molecule('water')
    mf = scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    beta, error = quadratic(mf, frequency)
    assert error < 1.e-10
    values = []
    for c in (80., 160., 320.):
        spinor = sp.solve(m, light_speed=c, conv_tol_grad=5.e-10)
        values.append(spinor.quadratic((frequency, frequency)).beta)
    limit = (values[0]-20*values[1]+64*values[2])/45
    assert_allclose(limit, beta, rtol=0., atol=3.e-7)
