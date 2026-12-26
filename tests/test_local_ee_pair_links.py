"""Padded batches of projected RHF and UHF EE links on ragged pair frames."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_ee_pair as ree, local_eom_pair as rp
from electrolites import local_uee_pair as uee, local_ueom_pair as up
from electrolites import _local_ee_pair_links as links
from electrolites import local_eom_pair_dyson as rd, local_ueom_pair_dyson as ud
from test_local_eom_pair import solver, water
from test_local_ueom_pair import _mf, _solver, NH2

__all__ = ['solver', 'water']
KINDS = ('uhf', 'singlet', 'triplet')


@pytest.fixture(scope='module')
def systems(solver):
    u = up.from_dlpno(_solver(_mf(NH2, '6-31g'), 'qro'))
    r = rp.from_dlpno(solver)
    assert not u.strong.all() and not r.strong.all()
    return {'uhf': (uee, u, {}), 'singlet': (ree, r, {}),
            'triplet': (ree, r, dict(triplet=True))}


def _unrestricted_frames(space, empty):
    rng = np.random.default_rng(51)
    frames = {}
    for key, values in space.frames.items():
        frames[key] = tuple(
            np.linalg.qr(rng.normal(size=(len(q),)*2))[0][:, :0 if empty else int(rng.integers(6))]
            for q in values)
    return uee.Space(space.occupied, space.nvir, frames)


def _payload(batch):
    total = 0
    for g in batch.grids:
        total += sum(x.nbytes for x in (*g.coef, g.source, g.target))
    if hasattr(batch, 'same'):
        total += batch.same.nbytes
    return total


@pytest.mark.parametrize('kind', KINDS)
def test_right_and_transpose(systems, kind):
    mod, ref, opt = systems[kind]
    p = mod.Problem(ref, mode='projected', batch_mb=512., **opt)
    direct = mod.Problem(ref, **opt)
    spaces = [p.local_space(), p.full_space()]
    if mod is uee:
        spaces.extend(_unrestricted_frames(spaces[1], e) for e in (False, True))
    assert p.batch_info is None and direct.batch_info is None
    for sp in spaces:
        x, y = np.random.default_rng(271).normal(size=(2, 3, sp.size))
        a, b = p.action(sp, x), p.action(sp, y, left=True)
        assert_allclose(a, direct.action(sp, x), atol=1e-10, rtol=0.)
        assert_allclose(b, direct.action(sp, y, left=True), atol=1e-10, rtol=0.)
        assert_allclose(a @ y.T, x @ b.T, atol=1e-10, rtol=0.)
        info = p.batch_info
        if not sp.blocks:
            assert info.rank == info.retained_bytes == 0
        else:
            assert info.max_rows >= 3 and not info.failures
            assert 0 < info.retained_bytes == _payload(p._op.batch)
            assert info.retained_bytes+info.work_bytes_per_row*info.max_rows <= info.limit_bytes
    p.clear_cache()
    assert p.batch_info is None


@pytest.mark.parametrize('kind', KINDS)
def test_row_split_and_budget(systems, kind):
    mod, ref, opt = systems[kind]
    p = mod.Problem(ref, mode='projected', batch_mb=300., **opt)
    sp = p.local_space()
    x = np.random.default_rng(881).normal(size=(5, sp.size))
    a, b = p.action(sp, x), p.action(sp, x, left=True)
    info = p.batch_info
    for n in (0, 1, 2):
        mb = (info.retained_bytes+n*info.work_bytes_per_row+.1)/1e6
        q = mod.Problem(ref, mode='projected', batch_mb=mb, **opt)
        assert_allclose(q.action(sp, x), a, atol=1e-10, rtol=0.)
        assert_allclose(q.action(sp, x, left=True), b, atol=1e-10, rtol=0.)
        assert q.cache_bytes == p.cache_bytes
        assert q.batch_info.max_rows == n
        assert q.batch_info.retained_bytes == (info.retained_bytes if n else 0)
    q = mod.Problem(ref, mode='projected', batch_mb=0, **opt).prepare(sp)
    assert q.batch_info is None


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('when', ['setup', 'last_product'])
def test_failure_after_allocation(systems, kind, when, monkeypatch):
    mod, ref, opt = systems[kind]
    p = mod.Problem(ref, mode='projected', batch_mb=300., **opt)
    sp = p.local_space()
    control = mod.Problem(ref, mode='projected', **opt)
    x = np.random.default_rng(32).normal(size=(4, sp.size))
    expected = control.action(sp, x, left=True)
    if when == 'setup':
        old = links._Grid.build

        def failure(self, *args):
            old(self, *args)
            if self.family == 'mixed':
                raise MemoryError('batch setup')

        monkeypatch.setattr(links._Grid, 'build', failure)
    else:
        g = p.prepare(sp)._op.batch.grids[-1]

        def failure(*args):
            raise MemoryError('batch product')

        monkeypatch.setattr(g, 'reduce', failure)
    assert_allclose(p.action(sp, x, left=True), expected, atol=1e-10, rtol=0.)
    assert p.batch_info.failures == 1 and p.cache_bytes > 0
    if when == 'setup':
        assert p.batch_info.max_rows == p.batch_info.retained_bytes == 0
    else:
        assert p.batch_info.max_rows == 2
    monkeypatch.undo()
    assert_allclose(p.action(sp, 2*x, left=True), 2*expected, atol=1e-10, rtol=0.)


@pytest.mark.parametrize('kind', KINDS)
def test_both_roots_and_bra(systems, kind):
    mod, ref, opt = systems[kind]
    p = mod.Problem(ref, mode='projected', batch_mb=128., **opt)
    control = mod.Problem(ref, mode='projected', **opt)
    sp = p.local_space()
    opts = dict(left=True, check_full=True, tol=1e-9,
                properties=False if kind == 'triplet' else 'fixed_t')
    a, b = (op.solve(sp, 2, **opts) for op in (p, control))
    assert_allclose(a.energies, b.energies, atol=1e-9, rtol=0.)
    assert_allclose(a.full_residual, b.full_residual, atol=1e-8, rtol=0.)
    if kind != 'triplet':
        dy = ud if kind == 'uhf' else rd
        assert_allclose(a.absorption.f, b.absorption.f, atol=1e-8, rtol=0.)
        assert_allclose(a.absorption.lam, b.absorption.lam, atol=1e-8, rtol=0.)
        # The RHF EE transition and Dyson fixtures solve different bra
        # equations when the ground singles residual is nonzero.
        bra = dy.solve_lambda(ref, sp, mode='projected', batch_mb=128.)
        plain = dy.solve_lambda(ref, sp, mode='projected')
        assert_allclose(bra.lam, plain.lam, atol=1e-9, rtol=0.)


@pytest.mark.parametrize('mod', [ree, uee])
def test_controls(mod):
    for value in (np.nan, np.inf, -1., True, np.bool_(False), 'auto'):
        with pytest.raises(ValueError, match='batch_mb'):
            mod.Problem(None, mode='projected', batch_mb=value)
    with pytest.raises(ValueError, match='projected'):
        mod.Problem(None, batch_mb=10.)
