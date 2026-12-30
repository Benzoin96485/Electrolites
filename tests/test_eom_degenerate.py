"""Complete EOM-CCSD derivative matrices, from defects to real crossings."""

from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc

from benchmarks import eom_degenerate as bench
from benchmarks import eom_degenerate_matrix as matrix
from benchmarks import eom_degenerate_orca as orca
from electrolites import _eom_degenerate as dense
from electrolites import eom_charged_grad as isolated
from electrolites import eom_degenerate as deg


@pytest.mark.parametrize('name', ['nh3', 'ch3', 'ch4'])
def test_directional_slopes(name):
    bench.check(name)


@pytest.mark.parametrize('fields', [False, True])
def test_independent_elements(fields):
    """Compare all four entries for IP, EA, neutral EE, CVS-IP and CVS-EE."""
    matrix.check('nh3', fields=fields)


@pytest.fixture(scope='module')
def nh3():
    return bench.reference('nh3')


@pytest.mark.parametrize('state', bench.NH3)
def test_covariance(nh3, state):
    """Rotate the actual states before *recomputing* the response."""
    cpu = bench.calculate(nh3, state)
    mix = np.array([[1.4, .6], [-.3, .58]])
    rot = bench.calculate(nh3, state, basis=mix)
    t = cpu.left @ rot.right.T
    assert np.linalg.cond(t) > 1.5
    assert_allclose(t @ rot.left, cpu.left, atol=1e-10, rtol=0)
    assert_allclose(t.T @ cpu.right, rot.right, atol=1e-10, rtol=0)
    assert nh3.l1 is nh3.l2 is None
    assert cpu.core_columns == (None if state[-1] is None else ((0,),))
    assert cpu.gap > 1e-3 and cpu.spread < 1e-10 and cpu.condition < 2

    for field in ('gradient_matrix', 'relative_gradient_matrix', 'dm1_matrix',
                  'difference_dm1_matrix'):
        expected = np.einsum('ai,ij...,jb->ab...', np.linalg.inv(t), getattr(cpu, field), t)
        assert_allclose(getattr(rot, field), expected, atol=2e-9, rtol=0)
    for field in ('mean_gradient', 'relative_mean_gradient', 'mean_dm1'):
        assert_allclose(getattr(rot, field), getattr(cpu, field), atol=2e-9, rtol=0)

    d = bench.directions('nh3')
    for v in (*d, d[0] - .25*d[1]):
        for relative in (True, False):
            slopes = cpu.slopes(v, relative=relative)
            g = cpu.branch_gradients(v, relative=relative)
            assert_allclose(rot.slopes(v, relative=relative), slopes, atol=2e-9, rtol=0)
            assert_allclose(rot.branch_gradients(v, relative=relative), g, atol=2e-9, rtol=0)
            assert_allclose(np.einsum('ia,kia->k', v, g), slopes, atol=1e-12, rtol=0)
            assert_allclose(cpu.slopes(-2*v, relative=relative), -2*slopes[::-1],
                            atol=1e-12, rtol=0)
    a, b = [rot.directional_matrix(v) for v in d]
    # A single basis cannot give the two branches as diagonal elements
    # for all directions, even though the trace still gives the mean.
    assert np.max(abs(a @ b - b @ a)) > 1e-4
    assert max(np.max(abs(x - x.T)) for x in (a, b)) > 1e-3

    slopes, axes = cpu.branching_plane()
    new, other = rot.branching_plane()
    assert_allclose(slopes, new, atol=2.e-9, rtol=0)
    x, y = axes.reshape(2, -1), other.reshape(2, -1)
    assert_allclose(x.T @ x, y.T @ y, atol=2.e-8, rtol=0)
    for v in d:
        assert_allclose(np.linalg.norm(slopes*(x @ v.ravel())),
                        np.ptp(rot.slopes(v)), atol=2.e-9, rtol=0)


def test_signed_squared_gap_modes(nh3):
    r = deg.kernel(nh3, [1, 2])
    # A model with a real splitting in two directions and a complex pair
    # in a third. Keep the sign even after a nonorthogonal change of basis.
    x, y, z = np.eye(12)[:3].reshape(3, 4, 3)
    a = np.array([[2*x, 1.5*y+z], [1.5*y-z, -2*x]])
    s = np.array([[2., .6], [.3, 1.1]])
    r = replace(r, gradient_matrix=np.einsum('ia,abxy,bj->ijxy', np.linalg.inv(s), a, s))
    w, u = r.squared_gap_modes()
    assert_allclose(w, [16., 9., -4.], atol=1.e-12, rtol=0)
    assert_allclose(abs(u), [x, y, z], atol=1.e-13, rtol=0)
    with pytest.raises(ValueError, match='complex'):
        r.branching_plane()
    with pytest.raises(ValueError, match='not real'):
        r.slopes(z)
    for kw in (dict(rtol=1.), dict(atol=-1.), dict(atol=np.inf), dict(rtol=True)):
        with pytest.raises(ValueError, match='rtol'):
            r.squared_gap_modes(**kw)
    with pytest.raises(ValueError, match='two degenerate'):
        replace(r, indices=(0, 1, 2)).branching_plane()
    with pytest.raises(ValueError, match='finite real'):
        replace(r, gradient_matrix=a.astype(complex)).branching_plane()
    for block, rank in ((a*0., 0), (a*x, 1)):
        simple = replace(r, gradient_matrix=block)
        assert simple.squared_gap_modes()[1].shape == (rank, 4, 3)
        with pytest.raises(ValueError, match='independent'):
            simple.branching_plane()
    real = replace(r, gradient_matrix=a*(x+y))
    slopes, axes = real.branching_plane()
    assert_allclose(slopes, [4., 3.], atol=1.e-14)
    assert_allclose(abs(axes), [x, y], atol=1.e-14)


def test_full_multiplicity():
    mc = bench.reference('ch4')
    for part in ([0, 1], [1, 2]):
        with pytest.raises(ValueError, match='complete'):
            deg.kernel(mc, part)


def test_unresolved_direction(nh3):
    """An unrestricted spin pair remains tied for spin-free displacements."""
    mc = cc.UCCSD(nh3._scf.to_uhf()).run(conv_tol=1e-12, conv_tol_normt=1e-11,
                                          max_cycle=180)
    with pytest.raises(ValueError, match='isolated'):
        isolated.kernel(mc, 'IP')
    r = deg.kernel(mc, (0, 1), 'IP')
    lone = isolated.kernel(nh3, 'IP', z_tol=1e-10)
    assert_allclose(r.mean_gradient, lone.gradient, atol=1e-8, rtol=0)
    v = bench.directions('nh3')[0]
    assert_allclose(r.slopes(v), np.sum(lone.gradient*v), atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match='split'):
        r.branch_gradients(v)
    with pytest.raises(ValueError, match='not degenerate'):
        deg.kernel(mc, (0, 1), 'IP', spin='alpha')


def test_direction_validation(nh3):
    r = deg.kernel(nh3, [1, 2])
    v = bench.directions('nh3')[0]
    for bad in (v.ravel(), v.astype(complex), v * np.nan, v.astype(bool)):
        with pytest.raises(ValueError, match='direction'):
            r.slopes(bad)
    with pytest.raises(ValueError, match='relative'):
        r.directional_matrix(v, relative=0)
    assert_allclose(r.slopes(0*v), 0.)
    for a, msg in (([[0, 1], [-1, 0]], 'not real'), ([[1, .1], [0, 1]], 'conditioned')):
        fake = replace(r, gradient_matrix=np.einsum('ij,ax->ijax', a, v))
        with pytest.raises(ValueError, match=msg):
            fake.slopes(v)


def test_degeneracy_guards():
    m = (0, 1)
    for a, msg in (
        ([[1, 1], [0, 1]], 'defective'),
        ([[1, 0, 2e6], [0, 1, 0], [0, 0, 2]], 'ill-conditioned'),
        ([[1, .1], [-.1, 1]], 'not real'),
        (np.diag([1., 1., 1.+1e-8]), 'isolated'),
        (np.diag([1., 1.+1e-7]), 'not degenerate'),
        (np.diag([1., np.nan]), 'finite'),
        (np.eye(2, dtype=complex), 'real'),
    ):
        with pytest.raises(ValueError, match=msg):
            dense.eigenspace(np.asarray(a), m)
    # Only a distant spectator has a complex conjugate pair.
    a = np.diag([1., 1., 2., 2.])
    a[2, 3], a[3, 2] = .1, -.1
    r = dense.eigenspace(a, m)
    assert_allclose(r.left @ r.right.T, np.eye(2), atol=1e-12)
    assert_allclose(r.gap, np.hypot(1., .1), atol=1e-12)


def test_validation(nh3):
    for ix in (None, 1, [0], [True, 2], [1., 2], [-1, 0], [1, 1], [0, 2], [2, 1], [900, 901]):
        with pytest.raises(ValueError):
            deg.kernel(nh3, ix)
    for kw in ({'sector': 'SF'}, {'sector': 'EA', 'core': 0}, {'spin': 'alpha'},
               {'sector': 'EE', 'spin': 'beta'}, {'z_tol': np.nan}):
        with pytest.raises(ValueError):
            deg.kernel(nh3, [1, 2], **kw)
    for s in (np.ones((2, 2)), np.diag([1., 1e-7]), np.eye(2)*1e-6, np.eye(3),
              np.eye(2, dtype=complex), [1., 2.], np.diag([1., np.inf])):
        with pytest.raises(ValueError, match='basis'):
            deg.kernel(nh3, [1, 2], basis=s)
    with pytest.raises(ValueError, match='not degenerate'):
        deg.kernel(nh3, [0, 1])
    with pytest.raises(MemoryError, match='complete'):
        dense.solve(nh3, None, False, False, 'EA', [0, 1], range(10**7), 10**7, None, None)


def test_orca():
    data = json.loads(orca.DATA.read_text())
    assert set(data['rows']) == {orca._key(job) for job in orca.jobs()}
    assert_allclose(data['direction'], bench.directions('nh3')[1])
    for k in bench.SHIFTS:
        for i in (2, 3):
            row = data['rows'][f'EE_{k}_{i}']
            assert row['current'] == i and abs(row['first']-row['final']) < 6e-10
            assert abs(row['energy']-row['final']) > .05
            assert_allclose([row['engrad_energy'], row['property_final']], row['final'],
                            atol=1e-11, rtol=0)
            assert_allclose(row['engrad_gradient'], row['gradient'], atol=5.1e-10, rtol=0)
    orca.check(data)
