"""Independent determinant sensitivities of signed spin-pair observables."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc import eom_uccsd

from benchmarks.local_uee_pair_external import _reference
from benchmarks.local_ueom_pair_goal import POLICY, WINDOW
from electrolites import local_uee_pair as ee, local_ueom_pair_dyson as dy
from electrolites import _local_ueom_pair_goal as source
from electrolites._local_eom_goal import _rank
from electrolites._local_uee_pair_refine import Select, _modes
from electrolites import local_ueom_pair_goal as goal
from electrolites import local_ueom_pair_response as response
from test_local_uee_pair import _truncate, h5, model
from test_local_ueom_pair_response import _direct, _frames, _roots
from test_ueom_dyson import _exp_action, _state

__all__ = ['h5', 'model']


def _observables(m, states, lam):
    """All columns of the exact Lambda derivative in physical determinant order."""
    no = sum(m.full.nocc)
    dground = _exp_action(-m.t.T, m.basis, no)
    ground = _exp_action(-m.t.T, m.phi, no)+dground @ lam

    def state(sector, op, vectors):
        return np.column_stack([_state(sector, op, m.spins, y, m.phi,
                                       m.ops[:no], m.ops[no:]) for y in vectors])

    for row in states[:-1]:
        sector = row.space.sector
        s = int(row.space.spin == 'beta')
        field = [op if sector == 'IP' else op.T
                 for op, t in zip(m.ops, m.spins) if t == s]
        eom = getattr(eom_uccsd, 'EOM'+sector)(m.cc)
        v, w = [state(sector, eom, row.space.expand(x)) for x in (row.right, row.left)]
        ket = _exp_action(m.t, v, no)
        bra = _exp_action(-m.t.T, w, no)
        c = bra.T @ np.column_stack([op @ m.ket for op in field])
        g = ket.T @ np.column_stack([op @ ground for op in field])
        dg = sum(c[:, k, None]*(ket.T @ (op @ dground)) for k, op in enumerate(field))
        yield np.sum(c*g, axis=1), dg

    row = states[-1]
    right, left = (m.full.project(row.space, x) for x in (row.right, row.left))
    ket = _exp_action(m.t, m.basis @ right.T-np.outer(m.phi, right @ lam), no)
    bra = _exp_action(-m.t.T, m.basis @ left.T, no)
    values = np.zeros(len(row.energies))
    gradient = np.zeros_like(right)
    for component in -m.cc.mol.intor_symmetric('int1e_r', comp=3):
        op = 0.
        for spin, coeff in enumerate(m.cc.mo_coeff):
            a = [f for t, f in zip(m.spins, m.ops) if t == spin]
            d = coeff.T @ component @ coeff
            op = op+sum(d[i, j]*(p.T @ q) for i, p in enumerate(a) for j, q in enumerate(a))
        c = (2./3.)*row.energies*(bra.T @ (op @ m.ket))
        values += c*(ground @ (op @ ket))
        dg = (dground.T @ (op @ ket)).T-(ground @ (op @ m.ket))*right
        gradient += c[:, None]*dg
    yield values, gradient


@pytest.mark.parametrize('mode', ('projected', 'direct'))
def test_forward(model, mode):
    m = model
    p = ee.Problem(m.ref, mode=mode, tile=5)
    singles = dy._singles(p._h)
    for sp in (m.full, _frames(m.full), _truncate(m.full, 1)):
        e = np.eye(sp.size)
        a = m.full.project(sp, e)
        y = source.forward(p, sp, singles, e)
        assert_allclose(y, a @ m.k.T @ a.T, atol=3e-12, rtol=0.)


def test_gradient(model):
    m = model
    sp = _frames(m.full)
    p = ee.Problem(m.ref)
    x = dy.solve_lambda(m.ref, sp, mode='projected', tol=1e-11)
    # Arbitrary nonstationary Lambda tests the quadratic EE terms.
    x = replace(x, lam=np.random.default_rng(346).normal(size=sp.size)*.1)
    rows = _roots(m.ref)
    weights = np.array([1., -.7])
    exact = _observables(m, rows, m.full.project(sp, x.lam))
    for r, (values, grad) in zip(rows, exact, strict=True):
        cls = source.Neutral if r.space.sector == 'EE' else source.Charged
        obj = cls(p._h, x, r, weights)
        assert_allclose(obj.values, values, atol=3e-12, rtol=0.)
        analytic = source._pack(m.full, obj.singles, obj.pair)
        assert_allclose(analytic, weights @ grad, atol=3e-12, rtol=0.,
                        err_msg=f'{r.space.sector} {r.space.spin}')


@pytest.mark.parametrize('mode', ('direct', 'projected'))
def test_dual_and_pair_decomposition(model, mode):
    """Compare values, first-order terms and every pair with direct complements."""
    m = model
    sp = _frames(m.full)
    p, x, residual, u, z, gap = _direct(m, sp)
    shift = u+p @ z
    rows = _roots(m.ref)
    weights = np.array([1., .35])
    config = dict(mode=mode, tol=1e-11)
    joint = response.solve(m.ref, *rows, space=sp, **config)
    exact = _observables(m, rows, p @ x)
    for row, (values, grad), field in zip(rows, exact, joint.shifts, strict=True):
        result = goal.estimate(joint.bra, row, weights=weights, **config)
        g = weights @ grad
        v = np.linalg.solve(p.T @ m.k @ p, p.T @ g)
        sensitivity = g-m.k @ p @ v
        assert_allclose(p.T @ sensitivity, 0., atol=1e-13)
        assert_allclose(result.value, weights @ values, atol=3e-12)
        assert_allclose(result.gradient_norm, np.linalg.norm(g), atol=3e-12, rtol=0.)
        assert_allclose(result.dual, v, atol=3e-12, rtol=0.)
        assert result.dual_residual < 1e-11 and result.dual_calls
        assert_allclose(result.full_residual, np.linalg.norm(residual), atol=3e-12, rtol=0.)
        assert_allclose(result.bra.minimum_gap, gap, atol=3e-12, rtol=0.)
        assert_allclose(result.linear_shift, g @ shift, atol=3e-12, rtol=0.)
        assert np.all(abs(result.pair_shifts) <= result.pair_bounds+1e-15)
        assert len(result.pair_shifts) == len(sp.pairs)
        for i, pair in enumerate(m.full.pairs):
            a, b = sensitivity[pair.sl], u[pair.sl]
            assert_allclose(result.pair_shifts[i], a @ b, atol=3e-12, rtol=0.)
            assert_allclose(result.pair_sensitivity[i], np.linalg.norm(a), atol=3e-12, rtol=0.)
            assert_allclose(result.pair_bounds[i], np.linalg.norm(a)*np.linalg.norm(b),
                            atol=3e-12, rtol=0.)
        if row.space.sector != 'EE':
            assert_allclose(result.linear_shift, weights @ field.residue_shift, atol=3e-12)
        else:
            # The exact strength change includes a quadratic r0 term.
            opposite = list(_observables(m, rows, p @ x-shift))[-1][0]
            assert_allclose(result.linear_shift, .5*weights @ (field.corrected.f-opposite),
                            atol=3e-12, rtol=0.)


def _active(model, row, **options):
    space = _frames(model.full, 1)
    return goal.refine(model.ref, row, space=space, mode='projected', target=1e-7, tol=1e-11,
                       coverage=.78, add=2, tie_tol=1e-10, **options)


def test_paths(model):
    m = model
    rows = _roots(m.ref)
    direct = np.linalg.solve(m.k.T, -m.b)
    expected = list(_observables(m, rows, direct))
    for i in (0, 3, 4):
        path = _active(m, rows[i], weights=[1., 0.], max_steps=20, warm_start=True)
        assert path.converged
        assert np.all(np.diff([x.bra.space.size for x in path.steps]) > 0)
        for x in path.steps:
            y = m.full.project(x.bra.space, x.bra.lam)
            assert_allclose(x.full_residual, np.linalg.norm(m.k.T @ y+m.b), atol=2e-12)
            assert x.bra.projected_residual < 1e-11 and x.dual_residual < 1e-11
        assert_allclose(path.steps[-1].values, expected[i][0], atol=1e-7, rtol=0.)
        assert path.steps[0].linear_bound >= abs(path.steps[0].linear_shift)
        assert path.steps[-1].linear_bound < 1e-7
        assert path.steps[0].selection_gap > 1e-7
        assert not path.warnings


def _projectors(a, b, tol=2e-10):
    assert a.size == b.size
    for key, frames in a.frames.items():
        for x, y in zip(frames, b.frames[key]):
            assert_allclose(x @ x.T, y @ y.T, atol=tol, rtol=0.)


def test_root_covariance(model):
    """Change the basis within a tied model manifold, keeping the root trace."""
    mix = np.array([[1., -.38], [.9, 1.5]])
    for i, row in enumerate(_roots(model.ref)):
        a = replace(row, energies=np.repeat(row.energies[0], 2))
        b = replace(a, right=mix @ row.right, left=np.linalg.solve(mix.T, row.left))
        with pytest.raises(RuntimeError, match='near-degenerate'):
            _active(model, a, weights=[1., 0.], max_steps=2)
        if i == 0:
            allowed = _active(model, a, weights=[1., 0.], max_steps=1, allow_sensitive=True)
            assert any('basis sensitive' in x for x in allowed.warnings)
        p, q = [_active(model, r, max_steps=3) for r in (a, b)]
        assert any('equal weights' in x for x in p.warnings)
        for x, y in zip(p.steps, q.steps, strict=True):
            assert_allclose(x.value, y.value, atol=1e-11, rtol=0.)
            assert_allclose(x.pair_shifts, y.pair_shifts, atol=1e-11, rtol=0.)
            assert_allclose(x.pair_bounds, y.pair_bounds, atol=1e-11, rtol=0.)
            assert_allclose(x.gradient_norm, y.gradient_norm, atol=1e-11, rtol=0.)
            _projectors(x.bra.space, y.bra.space)


def test_rotation_and_origin(model):
    """Retained frame rotations, common origin, left and right rescaling."""
    sp = _frames(model.full)
    rng = np.random.default_rng(71)
    b = {k: tuple(q @ np.linalg.qr(rng.normal(size=(q.shape[1],)*2))[0] for q in values)
         for k, values in sp.frames.items()}
    other = ee.Space(sp.occupied, sp.nvir, b)
    x = _roots(model.ref)[-1]
    values = np.array([[-.8], [2.1]])
    y = replace(x, right=x.right*values, left=x.left/values)
    options = dict(mode='projected', add=1, coverage=.81, max_steps=4, target=1e-8,
                   tie_tol=1e-8, tol=1e-11)
    a = goal.refine(model.ref, x, space=sp, weights=[0., 1.], **options)
    with model.cc.mol.with_common_origin((1., -.2, 2.5)):
        b = goal.refine(model.ref, y, space=other, weights=[0., -2.], **options)
    for one, two in zip(a.steps, b.steps, strict=True):
        _projectors(one.bra.space, two.bra.space)
        assert_allclose(one.values, two.values, atol=2e-11, rtol=0.)
        assert_allclose(-2.*one.linear_shift, two.linear_shift, atol=2e-11, rtol=0.)
        assert_allclose(-2.*one.dual, one.bra.space.project(two.bra.space, two.dual),
                        atol=2e-11, rtol=0.)


def test_budget_and_guards(model):
    sp, ref = _frames(model.full, 1), model.ref
    x = _roots(ref)[-1]
    b = dy.solve_lambda(ref, sp, mode='projected')
    y = goal.estimate(b, x, mode='projected')
    assert y.linear_bound > 0. and 'upper root gap' in y.warnings[0]
    with pytest.raises(RuntimeError, match='external gap'):
        goal.estimate(b, x, min_gap=y.bra.minimum_gap)
    with pytest.raises(RuntimeError, match='projected residual'):
        goal.estimate(replace(b, lam=b.lam+1.), x)
    with pytest.raises(RuntimeError, match='upper window edge'):
        goal.estimate(b, replace(x, window_separation=1e-8))
    with pytest.raises(ValueError, match='paired'):
        goal.estimate(b, replace(x, left=None))
    for field, value in [('energies', x.energies+1j), ('right', x.right*1j)]:
        with pytest.raises(ValueError, match='real'):
            goal.estimate(b, replace(x, **{field: value}))
    with pytest.raises(ValueError, match='biorthogonal'):
        goal.estimate(b, replace(x, right=x.right*.4))
    for w in ([0., 0.], [1.], [1., np.nan], [1., 1j]):
        with pytest.raises(ValueError, match='weight'):
            goal.estimate(b, x, weights=w)
    for arg in ('floor', 'resolution', 'tol'):
        with pytest.raises(ValueError, match=arg):
            goal.refine(ref, x, target=1e-6, **{arg: 0.})
    for fun, args in [(dy.refine_lambda, (ref,)), (goal.refine, (ref, x))]:
        options = dict(space=sp, target=1e-8, mode='projected', add=2)
        with pytest.raises(ValueError, match='max_size'):
            fun(*args, **options, max_size=sp.size-1)
        for limit in (sp.size, sp.size+5):
            path = fun(*args, **options, max_size=limit)
            assert not path.converged
            dim = [(z.bra if hasattr(z, 'bra') else z).space.size for z in path.steps]
            assert max(dim) <= limit
            assert np.all(np.diff(dim) > 0)
            if limit == sp.size:
                assert len(dim) == 1
    full = dy.solve_lambda(ref, model.full, mode='projected')
    y = goal.estimate(full, x, mode='projected')
    assert y.full_residual < 1e-9 and y.linear_shift == y.linear_bound == 0.
    assert np.isinf(y.bra.minimum_gap)


def test_tied_activation_and_dimension_limits():
    occupied = (np.eye(2), np.eye(1))
    space = ee.Space(occupied, (4, 4), {
        (0, 0, 1, 0): (np.empty((4, 0)),),
        **{(0, 1, i, 0): (np.empty((4, 0)),)*2 for i in (0, 1)}
    })
    skew = np.kron(np.eye(2), [[0., -1.], [1., 0.]])
    for pair, matrix, size in zip(space.pairs, (skew, np.eye(4)), (6, 16)):
        # Even the first nonempty wedge/rectangle exceeds the nominal
        # rank increment when a four-dimensional singular space is tied.
        select = Select(space, add=1, coverage=.1, tie_tol=1e-8, keep_multiplets=True)
        select.observe(pair, (matrix[None],))
        assert select.finish().size == space.size+size
        assert select.finish(space.size+size-1) is space
    # Two distinct pairs share one score, so a ceiling cannot favor one.
    select = Select(space, add=1, coverage=.1, tie_tol=1e-8, keep_multiplets=True)
    for pair in space.pairs[1:]:
        select.observe(pair, (np.ones((1, 4, 4)),))
    assert select.finish(space.size+1) is space
    assert select.finish(space.size+2).size == space.size+2


def test_numerical_null_modes():
    for e in [0., 3e-15]:
        z = np.diag([e, e, 0., 0.])
        assert np.count_nonzero(_rank(z, np.eye(4), .01)) == 0
        modes, mass = _modes(z[None], np.empty((4, 0)), 1, tie_tol=.9)
        assert modes.shape == (4, 0) and not mass.size
    # The first two are tied. A zero and an exceedingly small relative
    # singular value must never cross the activation boundary.
    x = np.diag([2e4, 2e4, 5e-12, 0.])
    m, a = _modes(x[None], np.empty((4, 0)), 4, tie_tol=1e-8)
    assert m.shape == (4, 2)
    assert_allclose(a, [4e8, 4e8], atol=1e-13, rtol=0.)
    assert np.linalg.matrix_rank(_rank(x, np.eye(4), .01)) == 2


def test_physical_double_degeneracy():
    ref, _, _ = _reference('nh')
    p = ee.Problem(ref, mode='projected')
    x = p.solve(p.local_space(), 6, method='dense', left=True, window_gap=WINDOW)
    assert abs(x.energies[0]-x.energies[1]) < 1e-10
    mix = np.eye(6)
    mix[:2, :2] = [[1.5, -.8], [.1, .65]]
    y = replace(x, right=mix @ x.right, left=np.linalg.solve(mix.T, x.left))
    options = dict(POLICY, max_steps=3, tol=1e-11)
    w = [1., 1., 0., 0., 0., 0.]
    a, b = [goal.refine(ref, row, weights=w, **options) for row in (x, y)]
    assert [z.bra.space.size for z in a.steps] == [136, 190, 247]
    for left, right in zip(a.steps, b.steps, strict=True):
        _projectors(left.bra.space, right.bra.space, tol=1e-8)
        assert_allclose(left.value, right.value, atol=1e-10, rtol=0.)
        assert_allclose(left.linear_shift, right.linear_shift, atol=1e-10, rtol=0.)


def test_reduced_and_dark(model, monkeypatch):
    """Prohibit expanded coordinates and exercise a zero-gradient objective."""
    from electrolites import local_ueom as ue
    rows = _roots(model.ref)
    sp = _frames(model.full, 1)
    ref = model.ref
    opt = dict(space=sp, target=1e-7, mode='projected', max_steps=3, add=2,
               coverage=.9, tie_tol=1e-8)
    baseline = dy.refine_lambda(ref, weight='amplitude', keep_multiplets=True, **opt)

    def forbidden(*args, **kw):
        raise AssertionError('unexpected full tensor or vector')

    for cls in (ee.Space, ue.SpinSpace, ue.AttachmentSpace):
        for fn in ('expand', 'compress'):
            monkeypatch.setattr(cls, fn, forbidden)
    for fn in ('solve_lambda', 'ao2mo', 'init_amps'):
        monkeypatch.setattr(type(ref.cc), fn, forbidden)
    for x in (rows[1], rows[2], rows[-1]):
        path = goal.refine(ref, x, weights=[1., 0.], **opt)
        assert len(path.steps) > 1
        assert not path.converged
    dark = replace(rows[-1], energies=np.zeros(2))
    path = goal.refine(ref, dark, **opt)
    assert any('Zero observable' in msg for msg in path.warnings)
    for a, b in zip(baseline.steps, path.steps, strict=True):
        assert b.linear_shift == b.linear_bound == b.gradient_norm == b.dual_calls == 0.
        _projectors(a.space, b.bra.space)
