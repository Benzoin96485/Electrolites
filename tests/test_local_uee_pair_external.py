"""Independent determinant and split-Fock controls for open-shell neutral EE."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.linalg import block_diag, null_space

from electrolites import local_uee_pair as ee
from test_local_eom_external import _particles, _projected
from test_local_uee_pair import _truncate, h5, model
from test_local_ueom_pair import refs, solver, source

__all__ = ['h5', 'model', 'refs', 'solver', 'source']


def _matrix(space, fock):
    """Split each spin Fock by explicit projectors, then form Kronecker sums."""
    n = space.nocc
    h = [np.diag(u.T @ f[:len(u), :len(u)] @ u) for u, f in zip(space.occupied, fock)]
    v = [f[k:, k:] for k, f in zip(n, fock)]
    d = [np.zeros((space.ns, space.ns))]
    for p in space.pairs:
        s, t, i, j = p.key
        x = _particles(_projected(v[s], p.q), _projected(v[t], p.r), p.same)
        d.append(x-(h[s][i]+h[t][j])*np.eye(len(x)))
    return block_diag(*d)


def _reference(m, x):
    """Diagonal contribution of a Schur complement in the small Fock space."""
    sp = x.space
    embed = m.full.project(sp, np.eye(sp.size)).T
    omit = null_space(embed.T)
    d = _matrix(sp, m.ref._fock)
    assert_allclose(embed.T @ d @ omit, 0., atol=5e-14)
    aa, ab = embed.T @ m.j @ embed, embed.T @ m.j @ omit
    ba, dd = omit.T @ m.j @ embed, omit.T @ d @ omit
    z = x.external
    assert np.all(abs(z.pair_shifts) <= z.pair_bounds+1e-14)
    assert_allclose(z.minimum_gap, np.linalg.eigvalsh(dd)[0]-x.energies, atol=2e-12, rtol=0.)
    eta = 1e-3
    effective = np.block([[aa, eta*ab], [eta*ba, dd]])
    values = np.linalg.eigvals(effective)
    for k, (r, left, e) in enumerate(zip(x.right, x.left, x.energies)):
        y, w = ba @ r, ab.T @ left
        a = e*np.eye(len(dd))-dd
        u, v = np.linalg.solve(a, y), np.linalg.solve(a.T, w)
        assert_allclose(z.shift[k], w @ u/(r @ left), atol=1e-12, rtol=0.)
        column = x.left @ ab @ u
        column[k] += e
        assert_allclose(z.effective[:, k], column, atol=1e-12, rtol=0.)
        for value, field, norm in ((u, z.right_norm, r), (v, z.left_norm, left),
                                   (y, z.right_residual, r), (w, z.left_residual, left)):
            assert_allclose(field[k], np.linalg.norm(value)/np.linalg.norm(norm),
                            atol=1e-12, rtol=0.)
        for b, p in enumerate(m.full.pairs):
            yy, ww, uu, vv = [omit[p.sl] @ a for a in (y, w, u, v)]
            assert_allclose(z.pair_shifts[k, b], ww @ uu/(r @ left), atol=1e-12, rtol=0.)
            bound = np.sqrt(max(0., (yy @ uu)*(ww @ vv)))/abs(r @ left)
            assert_allclose(z.pair_bounds[k, b], bound, atol=1e-12, rtol=0.)
            assert_allclose(z.pair_right_residual[k, b], np.linalg.norm(yy)/np.linalg.norm(r),
                            atol=1e-12, rtol=0.)
            assert_allclose(z.pair_left_residual[k, b], np.linalg.norm(ww)/np.linalg.norm(left),
                            atol=1e-12, rtol=0.)
        adjusted = values[np.argmin(abs(values-e))]
        assert_allclose((adjusted-e)/eta**2, z.shift[k], atol=2e-7, rtol=0.)


@pytest.mark.parametrize('cap', [0, 1, 2])
def test_explicit(model, cap):
    p = ee.Problem(model.ref, mode='projected')
    sp = _truncate(model.full, cap)
    x = p.solve(sp, 2, method='dense', estimate=True)
    _reference(model, x)
    assert x.external.strong.all()
    assert_allclose(x.full_residual, np.maximum(x.external.right_residual,
                                               x.external.left_residual), atol=2e-13, rtol=0.)
    # Arbitrary signs and reciprocal scales must leave all estimates unchanged.
    a = np.array([-.4, 3.])[:, None]
    y = p.estimate(replace(x, right=a*x.right, left=x.left/a))
    for field in ('shift', 'bound', 'right_norm', 'left_norm', 'right_residual', 'left_residual'):
        assert_allclose(getattr(x.external, field), getattr(y, field), atol=1e-13, rtol=0.)


def test_full_and_guards(model):
    p, sp = ee.Problem(model.ref), model.full
    x = p.solve(sp, 2, method='dense', estimate=True)
    z = x.external
    for v in (z.shift, z.bound, z.right_norm, z.left_norm, z.right_residual, z.left_residual):
        assert_array_equal(v, 0.)
    assert np.all(np.isinf(z.minimum_gap))
    assert_array_equal(z.effective, np.diag(x.energies))
    assert_array_equal(z.spectrum, x.energies)
    assert_allclose(x.energies, np.sort(np.linalg.eigvals(model.j).real)[:2], atol=1e-12, rtol=0.)
    with pytest.raises(ValueError, match='weight'):
        p.refine(sp, target=1e-8, weight='wrong')
    for value in (True, -1., 1., np.nan):
        with pytest.raises(ValueError, match='tie_tol'):
            p.refine(sp, target=1e-8, tie_tol=value)
    with pytest.raises(ValueError, match='min_gap'):
        p.estimate(x, min_gap=np.nan)
    with pytest.raises(ValueError, match='paired'):
        p.estimate(replace(x, left=None))
    with pytest.raises(ValueError, match='reference'):
        p.estimate(replace(x, _reference=replace(model.ref)))
    with pytest.raises(ValueError, match='finite real'):
        p.estimate(replace(x, energies=x.energies+1j))
    with pytest.raises(ValueError, match='singular'):
        p.estimate(replace(x, left=x.left*0.))
    local = _truncate(sp, 1)
    with pytest.raises(RuntimeError, match=r'EE external gap .* pair .* root'):
        p.solve(local, 2, method='dense', estimate=True, min_gap=100.)
    with pytest.raises(RuntimeError, match='external gap'):
        p.refine(local, 2, target=1e-6, weight='amplitude', min_gap=100.)
    # Guard applies at equality too.
    y = p.solve(local, 2, method='dense', estimate=True)
    with pytest.raises(RuntimeError, match='external gap'):
        p.estimate(y, min_gap=y.external.minimum_gap.min())


def test_refinement_and_warnings(model):
    p = ee.Problem(model.ref, mode='projected')
    sp = _truncate(model.full, 0)
    x = p.solve(sp, 2, method='dense')
    assert x.external is x.full_residual is x.left is None
    path = p.refine(sp, 2, weight='amplitude', method='dense', target=1e-8,
                    add=1, max_steps=12, coverage=.9)
    assert path.converged and len(path.steps) > 1
    assert len(path.matches) == len(path.steps)-1
    start, end = path.steps[0], path.steps[-1]
    assert_allclose(x.energies, start.energies, atol=1e-13, rtol=0.)
    assert_allclose(end.energies, np.sort(np.linalg.eigvals(model.j).real)[:2],
                    atol=1e-11, rtol=0.)
    assert end.external.right_residual.max() <= path.target
    assert end.external.left_residual.max() <= path.target
    assert all(a.space.size < b.space.size for a, b in zip(path.steps, path.steps[1:]))
    # Exercise the state diagnostics at a controlled degeneracy of the
    # diagonal energies. The residuals are held fixed outside the retained span.
    levels = start.energies[0]+np.array([0., 2e-9])
    z = p.estimate(replace(start, energies=levels))
    assert any('near-degenerate roots 1 and 2' in v for v in z.warnings)
    a = replace(start, energies=levels, external=z)
    b = replace(a, right=a.right[::-1], left=a.left[::-1])
    warnings = ee.Path((a, b), 1.e-8).warnings
    assert 'step 1, unresolved match for previous root 1' in warnings
    assert any('step 0, near-degenerate' in w for w in warnings)
    crossing = replace(start, right=start.right[::-1], left=start.left[::-1])
    assert 'step 1, previous root 1 now matches root 2' in ee.Path((start, crossing), 1.e-8).warnings


def test_degenerate_subspace(model):
    """A controlled doublet in the retained block of the H5 determinant problem."""
    m, p = model, ee.Problem(model.ref)
    sp = _truncate(m.full, 1)
    x = p.solve(sp, 2, method='dense', left=True)
    e = float(x.energies.mean())
    a = replace(x, energies=np.full(2, e))
    z = p.estimate(a)
    assert_allclose(z.effective.diagonal(), e+z.shift, atol=1e-13, rtol=0.)
    mix = np.array([[1., .4], [.7, -2.]])
    b = replace(a, right=mix @ x.right, left=np.linalg.solve(mix.T, x.left))
    y = p.estimate(b)
    assert_allclose(y.effective, np.linalg.solve(mix.T, z.effective @ mix.T),
                    atol=1e-13, rtol=0.)
    assert_allclose(y.spectrum, z.spectrum, atol=1e-13, rtol=0.)
    assert np.max(abs(y.shift-z.shift)) > 1e-6
    for left in (False, True):
        assert_allclose(a.subspace_cosines(b, (0, 1), (1, 0), left=left),
                        1., atol=1e-13, rtol=0.)
    for invalid in ((), [1, 1], [-1], [False], [3]):
        with pytest.raises(ValueError, match='indices'):
            a.subspace_cosines(b, invalid)
    with pytest.raises(ValueError, match='equally'):
        a.subspace_cosines(b, [0], [0, 1])
    with pytest.raises(ValueError, match='left'):
        a.subspace_cosines(replace(b, left=None), [0], left=True)
    # With each tied side orthonormalized separately, changing the root
    # basis does not change the selected projectors.
    spaces = [p._assess(root, True, .01, 1, .7, True)[1] for root in (a, b)]
    assert spaces[0].size == spaces[1].size > sp.size
    for key in sp.frames:
        for q, r in zip(spaces[0].frames[key], spaces[1].frames[key]):
            assert_allclose(q @ q.T, r @ r.T, atol=1e-11, rtol=0.)
    # Split the exact degenerate root block by scaling only the coupling
    # to omitted determinants. Its curvature equals the model spectrum.
    embed = m.full.project(sp, np.eye(sp.size)).T
    omit = null_space(embed.T)
    ab = x.left @ embed.T @ m.j @ omit
    ba = omit.T @ m.j @ embed @ x.right.T
    dd = omit.T @ _matrix(sp, m.ref._fock) @ omit
    eta = 1.e-3
    coupled = np.block([[e*np.eye(2), eta*ab], [eta*ba, dd]])
    w = np.linalg.eigvals(coupled)
    roots = w[np.argsort(abs(w-e))[:2]]
    assert_allclose(np.sort_complex(e+(roots-e)/eta**2), z.spectrum, atol=2e-7, rtol=0.)


def test_complex_model_spectrum(model):
    """Real unperturbed roots with opposite signs in the two cross couplings."""
    from electrolites._local_uee_pair_external import FockModel

    space = _truncate(model.full, 0)
    x = ee.Problem(model.ref).solve(space, 2, method='dense', left=True)
    fock = tuple(np.diag(np.r_[np.zeros(o), np.ones(v)])
                 for o, v in zip(space.nocc, space.nvir))
    rows = np.eye(space.size)[:2]
    x = replace(x, energies=np.zeros(2), right=rows, left=rows,
                _reference=replace(model.ref, _fock=fock))
    obs = FockModel(x, .01)
    b, p = next((b, p) for b, p in enumerate(space.pairs) if not p.same)
    right = np.zeros((2, *space.nvir))
    right[0, 0, 0] = right[1, 0, 1] = 1.
    left = right[::-1].copy()
    left[1] *= -1.
    obs.observe(b, p, [right, left])
    z = obs.finish()
    assert_array_equal(z.shift, 0.)
    assert_allclose(z.effective, [[0., -.5], [.5, 0.]], atol=1e-15, rtol=0.)
    assert_allclose(z.spectrum, [-.5j, .5j], atol=1e-15, rtol=0.)
    assert any('complex eigenvalues' in w for w in z.warnings)


def test_open_shell_strong_and_weak(refs, monkeypatch):
    _, ref = refs
    p = ee.Problem(ref, mode='projected', batch_mb=128.)
    sp = p.local_space()
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected lifting to a full determinant space')

    for name in ('expand', 'compress'):
        monkeypatch.setattr(ee.Space, name, forbidden)
    monkeypatch.setattr(ee.Problem, 'full_space', forbidden)
    opt = dict(nroots=2, tol=1e-9, max_cycle=160, max_space=60)
    before = p.solve(sp, left=True, check_full=True, **opt)
    z = p.estimate(before)
    assert z.strong.any() and not z.strong.all()
    for mask in (z.strong, ~z.strong):
        assert np.max(np.abs(z.pair_shifts[:, mask])) > 1e-5
        assert z.pair_right_residual[:, mask].max() > .01
        assert z.pair_left_residual[:, mask].max() > .01
    opt.update(add=2, target=.001, coverage=.9, max_steps=1)
    for mode in ('amplitude', 'residual'):
        path = p.refine(sp, weight=mode, estimate=True, **opt)
        x, y = path.steps
        assert y.space.size > x.space.size
        assert np.all(y.full_residual < x.full_residual)
        assert_array_equal(y.external.strong, z.strong)
        for side in (True, False):
            assert min(x.subspace_cosines(y, (0, 1), left=side)) > .9
        assert_allclose(x.energies, before.energies, atol=1e-10, rtol=0.)
        assert_allclose(x.full_residual, before.full_residual, atol=1e-10, rtol=0.)
        assert_allclose(x.external.shift, z.shift, atol=1e-10, rtol=0.)
    assert ref.cc.t2 is None


def test_coverage_relative_tolerance():
    """A second equal-spin direction nearly ties one at a coverage cut."""
    from electrolites._local_uee_pair_refine import Select
    from electrolites._local_uee_pair_space import labels

    o, v = (3, 1), (4, 1)
    frames = {key: tuple(np.eye(v[spin])[:, :3] for spin in range(key[0], key[1]+1))
              for key in labels(o)}
    sp = ee.Space(tuple(map(np.eye, o)), v, frames)
    for tol, extra in ((1e-12, 3), (1e-8, 6)):
        selection = Select(sp, 1, .5, tie_tol=tol)
        for b, p in enumerate(sp.pairs[:2]):
            error = np.zeros((1, 4, 4))
            error[0, 0, 3] = 1.-b*1e-10
            error[0, 3, 0] = -error[0, 0, 3]
            selection.observe(p, [error])
        assert selection.finish().size == sp.size+extra
