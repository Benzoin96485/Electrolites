"""RHF RI local IP/EA actions, exact adjoints, diagonal and omitted-space diagnostics."""
from copy import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom as le, local_eom_ri as ri
from benchmarks import local_eom_cosx, local_eom_ri
import test_local_eom as reference

h4, water = reference.h4, reference.water


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_randomized_connected_operator(water, sector):
    # Perturb both T1 and T2, retaining only the restricted exchange symmetry.
    c = copy(water)
    n, v = c.t1.shape
    rng = np.random.default_rng(249)
    c.t1 = c.t1+rng.uniform(-.04, .04, (n, v))
    y = rng.uniform(-.03, .03, c.t2.shape)
    c.t2 = c.t2+.5*(y+y.transpose(1, 0, 3, 2))
    u = np.linalg.qr(rng.normal(size=(n, n)))[0]
    blocks = {}
    for i in range(n):
        for j in range(i+1):
            k = (2*i+j) % (v+1)
            q = np.linalg.qr(rng.normal(size=(v, k)))[0]
            blocks[i, j] = q
            if i != j:
                blocks[j, i] = q @ np.linalg.qr(rng.normal(size=(k, k)))[0]
    frames = tuple(blocks[i, j] for i in range(n) for j in (range(n) if sector == 'IP' else [i]))
    space = le.LocalSpace(sector, u, frames)
    assert space.size < space.full_size and space.ranks.min() == 0
    mask = np.ones((n, n), dtype=bool)
    c.converged = False
    reference = le.BackTransformed(c, u, (), mask, mask, 'zero', c.e_tot, c.e_tot)
    p, full = ri.Problem(reference, sector, tile=3), le.Problem(reference, sector)
    j = full.matrix(space)
    assert_allclose(p.matrix(space), j, atol=1e-12, rtol=0)
    assert_allclose(p.diagonal(space), j.diagonal(), atol=1e-12, rtol=0)
    assert_allclose(p.action(space, np.eye(space.size), left=True), j, atol=1e-12, rtol=0)
    x = rng.normal(size=(3, space.size))
    expanded = space.expand(x)
    for left in (False, True):
        assert_allclose(p.action(space, x[1], left=left), full.action(space, x[1], left=left),
                        atol=1e-12, rtol=0)
        assert_allclose(p._image(space, expanded, left), full._image(space, expanded, left),
                        atol=1e-12, rtol=0)
        if sector == 'IP':
            from electrolites._local_eom_ri_residual import _parts
            energy = rng.normal(size=len(x))
            first, stream = _parts(p._h, p._op, space, x, energy, left, reverse=True)
            d = full._image(space, expanded, left)-energy[:, None]*expanded
            assert_allclose(first, d[:, :n], atol=1e-12, rtol=0)
            local = space._local(d).reshape(len(x), n, n, v)
            for j, (forward, reverse) in enumerate(stream):
                assert_allclose(forward, local[:, :, j], atol=1e-12, rtol=0)
                assert_allclose(reverse, local[:, j], atol=1e-12, rtol=0)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_no_external_vectors_in_davidson(water, monkeypatch, sector):
    space = le.pno_space(water, sector, cutoff=1e-4)
    target = le.Problem(water, sector).solve(space, 2, method='dense')

    def forbidden(*args, **kw):
        raise AssertionError('unexpected full-space operation')

    for owner, names in [(water, ['ao2mo']), (le.LocalSpace, ['compress', 'expand', '_local']),
                         (le.Problem, ['matrix'])]:
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    p = ri.Problem(water, sector).prepare(space)
    p.release_intermediates()
    assert p.action_bytes > 0
    roots = p.solve_local(space, 2, method='davidson')
    assert p._h is None
    assert roots.right.shape == (2, space.size)
    assert roots.projected_residual.max() < 1e-8
    assert_allclose(roots.left @ roots.right.T, np.eye(2), atol=1e-8)
    assert_allclose(roots.total_energies, target.total_energies, atol=1e-8, rtol=0)
    assert roots.full_residual is None
    checked = p.solve_local(space, 2, method='davidson', check_full=True)
    assert_allclose(checked.full_residual, target.full_residual, atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match='two reduced'):
        le.track(roots, target)
    path = p.refine_local(space, 2, method='davidson', target=1e-7, add=2, max_steps=6)
    assert path.converged
    assert len(path.steps) > 1 and all(x.accepted.all() for x in path.matches)
    assert_allclose(path.steps[0].full_residual, target.full_residual, atol=1e-8, rtol=0)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_limit_and_empty_spaces(water, sector):
    p = ri.Problem(water, sector, tile=2)
    target = le.kernel(water, le.full_space(water, sector), 2, dyson=True)
    space = le.pno_space(water, sector, cutoff=0.)
    roots = p.solve(space, 2, dyson=True)
    assert_allclose(roots.energies, target.energies, rtol=0, atol=1e-8)
    assert_allclose(roots.dyson.residue, target.dyson.residue, rtol=0, atol=1e-8)
    assert roots.full_residual.max() < 1e-8
    seed = le.pno_space(water, sector, cutoff=1., min_rank=0)
    assert not seed.ranks.any()
    result = p.refine(seed, 2, add=2, max_steps=6, target=1e-7)
    assert result.converged
    assert_allclose(result.steps[-1].energies, target.energies, atol=1e-8, rtol=0)
    assert result.steps[0].full_residual.min() > 1e-4
    reduced = p.refine_local(seed, 2, add=2, max_steps=6, target=1e-7)
    assert reduced.converged and len(reduced.steps) == len(result.steps)
    for a, b in zip(reduced.steps, result.steps):
        assert a.space.size == b.space.size
        assert_allclose(a.energies, b.energies, rtol=0, atol=1e-8)
        assert_allclose(a.full_residual, b.full_residual, rtol=0, atol=1e-8)
    for a, b in zip(reduced.matches, result.matches):
        assert_allclose(a.scores, b.scores, atol=1e-8)
    with pytest.raises(RuntimeError, match='Davidson'):
        p.solve_local(space, 2, method='davidson', max_cycle=1)


def test_dlpno_frozen_reference(water):
    solver = reference._dlpno(water, T_CUT_PNO=1e-4, T_CUT_PAIRS=.01)
    ref = le.back_transform(solver)
    for sector in ('IP', 'EA'):
        s = ref.local_space(sector)
        assert s.size < s.full_size
        a = le.kernel(ref, s, 2, dyson='fixed_t')
        b = ri.kernel(ref, s, 2, dyson='fixed_t')
        for x, y in ((a.energies, b.energies), (a.dyson.residue, b.dyson.residue),
                     (a.full_residual, b.full_residual)):
            assert_allclose(x, y, atol=2e-8, rtol=0)


def test_reference_validation(h4, water):
    with pytest.raises(TypeError, match='DFCCSD'):
        ri.Problem(h4, 'EA')
    with pytest.raises(ValueError, match='tile'):
        ri.Problem(water, 'IP', tile=0)
    with pytest.raises(ValueError, match='backend'):
        ri.Problem(water, 'IP', backend='auto')
    with pytest.raises(ValueError, match='sector'):
        ri.Problem(water, 'IP').prepare(le.full_space(water, 'EA'))
    with pytest.raises(ValueError, match='target'):
        ri.Problem(water, 'IP').refine_local(le.full_space(water, 'IP'), target=0.)


def test_water_chain_archive():
    records = json.loads(local_eom_ri.DATA.read_text())['records']
    for n in local_eom_ri.N:
        for sec in ('IP', 'EA'):
            key = f'{n}_{sec}_'
            loose, tight = [records[key+f'{cut:g}'] for cut in local_eom_ri.CUTOFFS]
            path = records[key+'adaptive']
            assert loose['retained'] < tight['retained'] <= loose['full']
            for row in (loose, tight):
                assert max(row['action_error']) < 2e-10
                assert max(row['projected']) < 1e-8
            assert path['dim'][0] == loose['retained']
            assert np.all(np.diff(path['dim']) > 0)
            assert max(path['residual'][-1]) <= .02 and path['norm_error'] < 2e-10
            assert min(path['scores']) > .99
            assert_allclose(path['energy'][-1], path['canonical'], atol=1e-4, rtol=0.)


def test_exchange_grid_controls():
    data = json.loads(local_eom_cosx.DATA.read_text())
    host, ext = data['host'], data['external']
    assert set(ext) == set(local_eom_cosx.cases())
    for key in ('ri_aoblas0', 'ri_aoblas3'):
        assert 'unavailable' in ext[key]['status'] and 'energy' not in ext[key]
    for label, ref in [('ri', 'ri'), ('exact', 'exact'), ('exact_x6', 'exact'),
                       ('ri_x6', 'ladder'), ('bt6', 'ladder')]:
        row = ext[label]
        assert row['residual'] <= 1e-8
        assert_allclose(row['energy'], np.array(host[ref]['energy'])[[0, 1, 5]],
                        atol=3e-6, rtol=0)
    assert ext['bt_off']['exchange'] == 'COSX'
    assert ext['ri_3e']['exchange'] == 'MO'
    assert ext['ri_x6']['points'] > ext['ri_x0']['points']
    assert ext['ri_x6']['energy'][2]-ext['ri_x0']['energy'][2] > 8e-4
