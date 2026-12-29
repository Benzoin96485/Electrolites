"""Independent tests of adaptive EE pair growth and the external Fock model."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf.cc import ccsd, eom_rccsd
import pytest
from scipy.linalg import null_space

from electrolites import local_eom as le, local_ee_pair as ee, local_eom_pair as pair
import test_local_eom
import test_local_eom_pair
from test_local_eom_pair import _random_space
from test_local_steom_pair import _exact
import test_steom

# Reuse the module-scoped pytest fixtures.
water = test_local_eom.water
solver = test_local_eom_pair.solver
fock_space = test_steom.fock_space


def _fock_matrix(ref, space, full):
    """Independent full-space one-body diagonal blocks in PySCF packing.

    H4 uses canonical occupied orbitals. Remove only cross-frame virtual
    blocks and off-diagonal occupied elements before applying F0.
    """
    n, v = ref.singles.shape
    oo, vv = ref._fock[:n, :n], ref._fock[n:, n:]
    assert_allclose(ref.occupied, np.eye(n))
    orbitals = {}
    for i, j in np.ndindex(n, n):
        q = space.domains.blocks[i*n+j]
        p = q @ q.T
        c = np.eye(v)-p
        orbitals[i, j] = p @ vv @ p+c @ vv @ c

    def matrix(x):
        y = np.empty_like(x)
        for (i, j), f in orbitals.items():
            y[i, j] = (f @ x[i, j]+x[i, j] @ f-(oo[i, i]+oo[j, j])*x[i, j])
        return y

    rows = []
    for row in full.expand(np.eye(full.size)):
        if space.triplet:
            s, (d, a) = eom_rccsd.vector_to_amplitudes_triplet(row, n+v, n)
            z = eom_rccsd.amplitudes_to_vector_triplet(0*s, (matrix(d), matrix(a)))
        else:
            s, a = ccsd.vector_to_amplitudes(row, n+v, n)
            z = ccsd.amplitudes_to_vector(0*s, matrix(a))
        rows.append(z)
    return full.compress(rows).T


@pytest.mark.parametrize('triplet', [False, True])
def test_external_full_matrix(fock_space, triplet):
    cc = fock_space[0]
    ref = _exact(cc)
    p = ee.Problem(ref, triplet=triplet)
    a, b = np.array([[.8], [.6]]), np.array([[-.6], [.8]])
    sp = ee.Space(le.LocalSpace('IP', ref.occupied, (a, b, -b, a[:, :0])), triplet)
    full = p.full_space()
    r = p.solve(sp, 2, estimate=True, method='dense')
    assert r.left is not None
    z = r.external
    assert np.max(z.right_norm) > .01
    eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(cc)
    h = eom.make_imds()
    basis = full.expand(np.eye(full.size))
    jac = full.compress(np.asarray([eom.matvec(x, h) for x in basis])).T
    u = full.compress(sp.expand(np.eye(sp.size))).T
    v = null_space(u.T)
    assert_allclose(u.T @ u, np.eye(sp.size), atol=1e-12)
    diagonal = v.T @ _fock_matrix(ref, sp, full) @ v
    b, c = u.T @ jac @ v, v.T @ jac @ u
    for i, e in enumerate(r.energies):
        a = e*np.eye(len(diagonal))-diagonal
        y = np.linalg.solve(a, c @ r.right[i])
        x = np.linalg.solve(a.T, b.T @ r.left[i])
        assert_allclose(z.shift[i], r.left[i] @ b @ y, atol=1e-11, rtol=0.)
        assert_allclose(z.right_norm[i], np.linalg.norm(y)/np.linalg.norm(r.right[i]),
                        atol=1e-11, rtol=0.)
        assert_allclose(z.left_norm[i], np.linalg.norm(x)/np.linalg.norm(r.left[i]),
                        atol=1e-11, rtol=0.)
        assert_allclose(z.minimum_gap[i], np.linalg.eigvalsh(diagonal)[0]-e, atol=1e-11)
    # Vary both couplings with the same scalar to check the actual
    # quadratic coefficient, without using the explicit inverse formula.
    eta = 1e-3
    mat = np.block([[u.T @ jac @ u, eta*b], [eta*c, diagonal]])
    w = np.linalg.eigvals(mat)
    idx = np.argmin(abs(w[:, None]-r.energies), axis=0)
    assert_allclose((w[idx]-r.energies)/eta**2, z.shift, atol=1e-7, rtol=0.)
    assert np.all(abs(z.pair_shifts) <= z.pair_bounds+1e-14)
    assert_allclose(z.pair_shifts, z.pair_shifts.transpose(0, 2, 1), atol=1e-14)
    assert np.all(abs(z.shift) <= z.bound+1e-14)
    raw = p.solve(sp, 2, method='dense')
    assert raw.left is raw.external is raw.full_residual is None
    assert_allclose(raw.energies, r.energies, atol=1e-12, rtol=0.)
    x = p.solve(full, 2, method='dense', estimate=True)
    assert_array_equal(x.external.shift, 0.)
    assert_array_equal(x.external.bound, 0.)
    assert np.isinf(x.external.minimum_gap).all()
    with pytest.raises(RuntimeError, match='external gap'):
        p.solve(sp, 2, method='dense', estimate=True, min_gap=10.)
    with pytest.raises(ValueError, match='min_gap'):
        p.solve(sp, 2, method='dense', estimate=True, min_gap=-1.)


@pytest.mark.parametrize('triplet', [False, True])
def test_pair_projection_and_tracking(solver, triplet):
    ref = pair.from_dlpno(solver)
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    a, b = p.local_space(), ee.Space(_random_space(ref, 'IP'), triplet)
    x = np.random.default_rng(217).normal(size=(3, a.size))
    assert_allclose(b.project(a, x), b.compress(a.expand(x)), atol=1e-12)
    assert_allclose(b.project(a, x[0]), b.compress(a.expand(x[0])), atol=1e-12)
    with pytest.raises(ValueError, match='same EE'):
        b.project(ee.Space(a.domains, not triplet), x)
    r = p.solve(a, 2, left=True)
    s = replace(r, energies=r.energies[::-1], left=-r.left[::-1], right=-r.right[::-1])
    m = ee.track(r, s)
    assert m.accepted.all()
    assert_array_equal(m.order, [1, 0])
    assert_allclose(m.scores, 1., atol=1e-11)
    assert any('now matches root' in w for w in ee.Path((r, s), .01).warnings)
    degenerate = replace(s, energies=np.full(2, s.energies[0]))
    assert any('unresolved' in w for w in ee.Path((r, degenerate), .01).warnings)
    a0, b0 = replace(r, left=None), replace(s, left=None)
    assert ee.track(a0, b0).accepted.all()
    with pytest.raises(ValueError, match='left-vector'):
        ee.track(a0, s)
    with pytest.raises(ValueError, match='fixed sector'):
        ee.track(r, replace(r, space=ee.Space(a.domains, not triplet)))


@pytest.mark.parametrize('triplet', [False, True])
def test_coverage(solver, triplet, monkeypatch):
    ref = pair.from_dlpno(solver, missing='zero')
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    sp = p.local_space()

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected full EE lift')

    for name in ('compress', 'expand'):
        monkeypatch.setattr(ee.Space, name, forbidden)
    kw = dict(target=1e-7, add=3, max_steps=1, estimate=True)
    all_directions = p.refine(sp, 2, **kw)
    same = p.refine(sp, 2, coverage=1., **kw)
    assert_allclose(same.steps[-1].energies, all_directions.steps[-1].energies,
                    rtol=0., atol=1e-8)
    marked = p.refine(sp, 2, coverage=.8, **dict(kw, max_steps=12))
    assert marked.steps[1].space.size < all_directions.steps[-1].space.size
    assert marked.converged and len(marked.matches) == len(marked.steps)-1
    assert marked.matches[-1].accepted.all()
    for old, new in zip(marked.steps, marked.steps[1:]):
        d = new.space.domains.ranks-old.space.domains.ranks
        assert np.all((0 <= d) & (d <= 3)) and np.max(d) > 0
        assert np.all(np.abs(new.external.shift) <= new.external.bound+1e-12)
        y = old.space.project(new.space, new.space.project(old.space, old.right))
        assert_allclose(y, old.right, atol=1e-12)
    for bad in (0, -1, 1.1, np.nan, True):
        with pytest.raises(ValueError, match='coverage'):
            p.refine(sp, 2, coverage=bad, **kw)
    with pytest.raises(ValueError, match='weight'):
        p.refine(sp, 2, weight='unknown', **kw)


@pytest.mark.parametrize('triplet', [False, True])
def test_external_invariant_to_pair_frames(solver, triplet):
    ref = pair.from_dlpno(solver, missing='mp2')
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    sp = p.local_space()
    rng = np.random.default_rng(3292)
    matrices = []
    for q in sp.domains.blocks:
        k = q.shape[1]
        matrices.append(q @ np.linalg.qr(rng.normal(size=(k, k)))[0])
    other = ee.Space(replace(sp.domains, blocks=tuple(matrices)), triplet)
    kw = dict(nroots=2, target=1e-5, max_steps=2, coverage=.88, weight='amplitude',
              add=2, tol=1e-9)
    paths = [p.refine(s, **kw) for s in (sp, other)]
    for x, y in zip(paths[0].steps, paths[1].steps):
        assert_array_equal(x.space.domains.ranks, y.space.domains.ranks)
        assert_allclose(x.energies, y.energies, atol=1e-8, rtol=0.)
        assert_allclose(x.external.pair_shifts, y.external.pair_shifts, atol=1e-8, rtol=0.)
        assert_allclose(x.external.minimum_gap, y.external.minimum_gap, atol=1e-7, rtol=0.)
        assert_allclose(ee.track(x, y).scores, 1., atol=1e-8, rtol=0.)


def test_triplet_first_direction_does_not_stop_early():
    from test_steom import ccsd as converged

    cc = converged('H 0 0 0; H 0 0 .74', '6-31g')
    ref = _exact(cc)
    sp = ee.Space(le.LocalSpace('IP', ref.occupied, (np.empty((3, 0)),)), True)
    p = ee.Problem(ref, triplet=True)
    for kind in ('residual', 'amplitude'):
        path = p.refine(sp, 1, method='dense', target=1e-8, add=1, max_steps=3, weight=kind)
        assert path.converged
        assert path.steps[0].space.size == path.steps[1].space.size
        assert path.steps[1].space.domains.ranks[0, 0] == 1
        assert path.steps[2].space.size > sp.size


def test_external_warnings():
    from electrolites._local_eom_external_checks import root_warnings

    marks = root_warnings(np.array([.2, .200000001, .21]),
                          np.array([0., 0., -.03]), np.array([0., 0., .04]))
    for label in ('near-degenerate', 'bounds overlap', 'exchange the order'):
        assert any(label in x for x in marks)
    assert not root_warnings(np.array([.2, .23]), np.zeros(2), np.full(2, .001))
