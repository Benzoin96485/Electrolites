"""No global T2 on the RHF pair path, including omitted-space diagnostics."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from electrolites import local_eom as le, local_eom_pair as pair, local_eom_ri as ri
from electrolites._local_eom_space import _rotate
import test_local_eom
from test_local_eom import _dlpno

# Reuse the module-scoped pytest fixtures.
water = test_local_eom.water


@pytest.fixture(scope='module')
def solver(water):
    return _dlpno(water, T_CUT_PAIRS=.01, T_CUT_PNO=1e-5)


@pytest.fixture(scope='module', params=('zero', 'mp2'))
def refs(solver, request):
    return (le.back_transform(solver, missing=request.param),
            pair.from_dlpno(solver, missing=request.param, tile=3))


def test_pair_amplitudes(refs):
    dense, local = refs
    assert local.cc.t1 is local.cc.t2 is None
    u = local.occupied
    assert_array_equal(local.strong, dense.strong)
    assert_array_equal(local.represented, dense.represented)
    assert not local.strong.all()
    assert_allclose(local.singles, u.T @ dense.cc.t1, atol=1e-12, rtol=0.)
    target = _rotate(dense.cc.t2, u)
    for i in range(len(u)):
        assert_allclose(local.doubles(i), target[i], atol=1e-12, rtol=0.)
    ranks = local.local_space('IP').ranks
    assert local.amplitude_bytes == 8*(local.singles.size + np.triu(ranks**2).sum())
    assert local.amplitude_bytes < dense.cc.t2.nbytes
    assert local.frame_bytes == 8*(u.size + local.singles.shape[1]*np.triu(ranks).sum())
    assert_allclose(local.e_reference, dense.e_reference, atol=1e-11, rtol=0.)
    assert local.e_corrected == dense.e_corrected


def _random_space(reference, sector):
    rng = np.random.default_rng(973)
    n, v = reference.singles.shape
    blocks = {}
    for i in range(n):
        for j in range(i+1):
            k = (i+2*j) % v
            q = np.linalg.qr(rng.normal(size=(v, k)))[0]
            blocks[i, j] = q
            if i != j:
                # Independent coordinates in each orientation of a pair.
                blocks[j, i] = q @ np.linalg.qr(rng.normal(size=(k, k)))[0]
    frames = tuple(blocks[i, j] for i in range(n) for j in (range(n) if sector == 'IP' else [i]))
    return le.LocalSpace(sector, reference.occupied, frames)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_both_sides_diagonal_and_full_image(refs, sector):
    dense, ref = refs
    target = le.Problem(dense, sector)
    local = pair.Problem(ref, sector, tile=3)
    cache = pair.Problem(ref, sector, mode='projected', tile=5)
    rng = np.random.default_rng(751)
    for space in (ref.local_space(sector), _random_space(ref, sector), ref.full_space(sector)):
        j = target.matrix(space, batch=12)
        x = rng.normal(size=(3, space.size))
        z = space.expand(x)
        for p in (local, cache):
            assert_allclose(p.diagonal(space), j.diagonal(), atol=1e-12, rtol=0.)
            if p is local:
                assert p.action_bytes == space.size*8
            p.release_intermediates()
            for left in (False, True):
                y = x @ (j if left else j.T)
                assert_allclose(p.action(space, x, left=left), y, atol=1e-12, rtol=0.)
                assert_allclose(p.action(space, x[1], left=left), y[1], atol=1e-12, rtol=0.)
                assert_allclose(p._image(space, z, left), target._image(space, z, left),
                                atol=1e-12, rtol=0.)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_streamed_davidson(solver, sector, monkeypatch):
    target = le.back_transform(solver)
    answer = le.Problem(target, sector).solve(target.local_space(sector), 2, method='dense')
    n, v = target.cc.t1.shape
    from electrolites import _local_eom_pno, _local_eom_space, _local_eom_ri_action

    def forbidden(*args, **kw):
        raise AssertionError('unexpected global transformation or assembly')

    def guard(function):
        def checked(*args, **kw):
            out = function(*args, **kw)
            if getattr(out, 'ndim', 0) == 4:
                assert sorted(out.shape) != sorted([n, n, v, v])
            return out
        return checked

    for owner, names in [(_local_eom_pno, ['_reference_eris', 'back_transform', '_rotate']),
                         (_local_eom_space, ['_rotate']), (le, ['back_transform']),
                         (_local_eom_ri_action, ['project']),
                         (le.LocalSpace, ['expand', 'compress', '_local']),
                         (le.Problem, ['matrix']), (type(target.cc), ['init_amps', 'ao2mo'])]:
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    for name in ('empty', 'zeros', 'einsum', 'stack'):
        monkeypatch.setattr(np, name, guard(getattr(np, name)))
    ref = pair.from_dlpno(solver, tile=3)
    p = pair.Problem(ref, sector, tile=3)
    space = ref.local_space(sector)
    roots = p.solve_local(space, 2, method='davidson', check_full=True)
    assert_allclose(roots.energies, answer.energies, atol=1e-9, rtol=0.)
    assert_allclose(roots.full_residual, answer.full_residual, atol=1e-8, rtol=0.)
    assert_allclose(roots.left @ roots.right.T, np.eye(2), atol=1e-9, rtol=0.)
    assert roots.projected_residual.max() < 1e-8
    assert ref.cc.t2 is None


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_empty_and_enlarged(solver, sector):
    ref = pair.from_dlpno(solver, missing='zero')
    bt = le.back_transform(solver, missing='zero')
    seed = ref.local_space(sector)
    empty = le.LocalSpace(sector, ref.occupied, tuple(q[:, :0] for q in seed.blocks))
    path = pair.Problem(ref, sector, mode='projected').refine_local(
        empty, 2, target=1e-7, add=4, max_steps=5)
    assert path.converged and len(path.steps) > 1
    x = pair.Problem(ref, sector).solve(empty, 2, method='dense')
    assert_allclose(x.full_residual, path.steps[0].full_residual, atol=1e-10, rtol=0.)
    control = ri.Problem(bt, sector)
    for roots in path.steps:
        s = roots.space
        y = control.solve_local(s, 2, check_full=True)
        assert_allclose(y.energies, roots.energies, atol=1e-8, rtol=0.)
        assert_allclose(y.full_residual, roots.full_residual, atol=1e-8, rtol=0.)


def test_full_ground_and_excitation_limit(water):
    s = _dlpno(water, T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
               T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PNO=0., F_CUT=0.,
               T_CUT_CLMO=0., T_CUT_CPAO=0.)
    ref = pair.from_dlpno(s)
    assert ref.strong.all()
    assert_allclose(ref.e_reference, water.e_tot, atol=1e-8, rtol=0.)
    for sector in ('IP', 'EA'):
        space = ref.local_space(sector)
        assert space.size == space.full_size
        p = pair.Problem(ref, sector)
        answer = le.kernel(water, le.full_space(water, sector), 2, method='dense')
        roots = p.solve_local(space, 2, method='davidson', check_full=True)
        assert_allclose(roots.total_energies, answer.total_energies, atol=1e-7, rtol=0.)
        assert roots.full_residual.max() < 1e-8


def test_rejects_misuse(solver):
    with pytest.raises(ValueError, match='missing'):
        pair.from_dlpno(solver, missing='fill')
    with pytest.raises(ValueError, match='completed'):
        pair.from_dlpno(None)
    r = pair.from_dlpno(solver)
    with pytest.raises(IndexError):
        r.doubles(len(r.occupied))
    with pytest.raises(TypeError, match='from_dlpno'):
        pair.Problem(solver, 'IP')
    with pytest.raises(ValueError, match='mode'):
        pair.Problem(r, 'IP', mode='global')
    with pytest.raises(ValueError, match='projected'):
        pair.Problem(r, 'IP', backend='gpu')
    p = pair.Problem(r, 'IP')
    with pytest.raises(ValueError, match='Lambda'):
        p.solve(r.local_space('IP'), dyson='fixed_t')
    s = r.local_space('IP')
    with pytest.raises(ValueError, match='occupied frame'):
        p.prepare(le.LocalSpace('IP', -s.occupied, s.blocks))
    with pytest.raises(ValueError, match='sector'):
        p.prepare(r.full_space('EA'))
