"""Independent joint-spin projections and streamed local RI diagnostics."""
from copy import copy
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc.dfuccsd import DFUCCSD
import pytest

from benchmarks import local_ueom_ri
from electrolites import local_ueom as le, local_ueom_ri as ri
from electrolites._local_ueom_ri_residual import _parts
import test_local_eom
import test_local_ueom
from test_local_ueom import AUX, NH2, _mf, _reference

# Reuse the module-scoped pytest fixtures.
water = test_local_eom.water
h5 = test_local_ueom.h5


@pytest.fixture(scope='module')
def nh2():
    c = DFUCCSD(_mf(NH2, '6-31g'), frozen=1)
    c.with_df.auxbasis = AUX
    c.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
    assert c.converged
    return c


def _rotation(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)))[0]


def _frames(rng, space):
    u = tuple(_rotation(rng, n) for n in space.nocc)
    if space.sector == 'IP':
        blocks = tuple(_rotation(rng, len(q))[:, :i % 5] for i, q in enumerate(space.blocks))
    else:
        blocks = tuple(tuple(_rotation(rng, len(q))[:, :(i+j) % 5]
                             for j, q in enumerate(frame))
                       for i, frame in enumerate(space.blocks))
    return replace(space, occupied=u, blocks=blocks)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_connected_open_shell(nh2, sector):
    """Perturb the two spins unequally. Keep pair antisymmetry exact."""
    c = copy(nh2)
    rng = np.random.default_rng(7321)
    c.t1 = tuple(t + .04*rng.normal(size=t.shape) for t in c.t1)
    c.t2 = tuple(k*d for k, d in zip((.78, 1.35, .84), c.t2))
    c.converged = False
    occ = tuple(map(np.eye, c.nocc))
    ref = le.BackTransformed(c, occ, {}, np.eye(c.nocc[0], dtype=bool),
                             'zero', c.e_tot, c.e_tot)
    p = ri.Problem(ref, sector, tile=5)
    full = le.Problem(ref, sector)
    for spin in ('alpha', 'beta'):
        a = le.full_space(c, spin, sector=sector)
        space = _frames(rng, a)
        assert not space.ranks.min() and space.size < a.size
        x = rng.normal(size=(4, space.size))
        z = space.expand(x)
        matrix = p.matrix(space)
        assert_allclose(p.diagonal(space), matrix.diagonal(), atol=2e-12, rtol=0)
        assert_allclose(p.action(space, np.eye(space.size), left=True), matrix,
                        atol=2e-12, rtol=0)
        for left in (False, True):
            y = full._image(space, z, left)
            assert_allclose(p.action(space, x, left=left), space.compress(y),
                            atol=2e-12, rtol=0)
            assert_allclose(p._image(space, z, left), y, atol=2e-12, rtol=0)
            energy = rng.normal(size=len(x))
            first, stream = _parts(p._h, p._op, space, x, energy, left)
            check = y-energy[:, None]*z
            assert_allclose(first, check[:, space._selected()[0]], atol=2e-12, rtol=0)
            for v, w in zip(stream, space._local(check), strict=True):
                assert_allclose(v, w, atol=2e-12, rtol=0)
            # The zero-cutoff endpoint is the joint-spin PySCF action.
            b = rng.normal(size=(2, a.size))
            q = full.action(a, b, left=left)
            assert_allclose(p.action(a, b, left=left), q, atol=2e-12, rtol=0)
            p.prepare(space)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
@pytest.mark.parametrize('spin', ['alpha', 'beta'])
def test_no_global_davidson(nh2, sector, spin, monkeypatch):
    space = le.pno_space(nh2, spin, sector=sector, cutoff=2e-4)
    p = ri.Problem(nh2, sector)
    target = p.solve(space, 2, method='dense')
    assert target.full_residual.max() > 1e-5
    assert space.size < space.sector_size < space.full_size

    def forbidden(*args, **kw):
        raise AssertionError('unexpected full-space operation')

    for obj, names in ((nh2, ['ao2mo']), (type(space), ['compress', 'expand', '_local']),
                       (le.Problem, ['matrix', '__init__'])):
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)
    p = ri.Problem(nh2, sector).prepare(space)
    p.release_intermediates()
    assert p.action_bytes > 0
    options = dict(method='davidson', max_space=55, max_cycle=160)
    roots = p.solve_local(space, 2, **options)
    assert p._h is p._fit is roots.full_residual is None
    assert roots.right.shape == (2, space.size)
    assert_allclose(roots.left @ roots.right.T, np.eye(2), atol=1e-8)
    assert_allclose(roots.total_energies, target.total_energies, atol=1e-8, rtol=0)
    path = p.refine_local(space, 2, add=3, target=1e-7, max_steps=6, **options)
    assert path.converged and len(path.steps) > 1
    assert_allclose(path.steps[0].full_residual, target.full_residual, atol=1e-8, rtol=0)
    assert path.steps[-1].full_residual.max() < 1e-7


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_empty_to_complete(nh2, sector):
    p = ri.Problem(nh2, sector)
    for spin in ('alpha', 'beta'):
        small = le.pno_space(nh2, spin, sector=sector, cutoff=1., min_rank=0)
        assert not small.ranks.any()
        # For two IP roots the fourth singular direction of some pair
        # residuals is below 1e-13. Compare paths using resolved directions.
        options = dict(method='dense', target=1e-7, add=2 if sector == 'IP' else 4,
                       max_steps=7)
        a = p.refine(small, 2, **options)
        b = p.refine_local(small, 2, **options)
        assert a.converged and b.converged
        for r, s in zip(a.steps, b.steps, strict=True):
            assert r.space.size == s.space.size
            assert_allclose(r.energies, s.energies, atol=1e-9, rtol=0)
            assert_allclose(r.full_residual, s.full_residual, atol=1e-9, rtol=0)
        for x, y in zip(a.matches, b.matches, strict=True):
            assert_allclose(x.scores, y.scores, atol=1e-8, rtol=0)
            assert np.array_equal(x.order, y.order)


def test_ri_reconstruction(monkeypatch):
    solver = _reference(_mf(NH2, 'sto-3g'), T_CUT_PAIRS=.03)

    def forbidden(*args, **kw):
        raise AssertionError('unexpected full AO to MO transform')

    with monkeypatch.context() as m:
        m.setattr(DFUCCSD, 'ao2mo', forbidden)
        ref = le.back_transform(solver)
        assert not ref.strong.all()
        for sector in ('IP', 'EA'):
            for spin in ('alpha', 'beta'):
                s = ref.local_space(spin, sector=sector)
                ri.Problem(ref, sector).solve_local(s, 2, check_full=True)
    c = ref.cc
    assert_allclose(c.e_corr, c.energy(c.t1, c.t2), atol=1e-12, rtol=0)
    for sector in ('IP', 'EA'):
        s = ref.local_space('beta', sector=sector)
        target = le.kernel(ref, s, 2, dyson='fixed_t')
        check = ri.kernel(ref, s, 2, dyson='fixed_t')
        assert_allclose(target.energies, check.energies, atol=1e-10, rtol=0)
        assert_allclose(target.dyson.residue, check.dyson.residue, atol=1e-9, rtol=0)


def test_ri_guardrails(nh2, h5):
    with pytest.raises(TypeError, match='DFUCCSD'):
        ri.Problem(h5, 'IP')
    with pytest.raises(ValueError, match='backend'):
        ri.Problem(nh2, 'EA', backend='other')
    with pytest.raises(ValueError, match='tile'):
        ri.Problem(nh2, 'IP', tile=False)
    p = ri.Problem(nh2, 'IP')
    s = le.pno_space(nh2, 'alpha', cutoff=1e-4)
    u = le.pno_space(nh2, 'alpha', cutoff=1e-4, rotation=tuple(map(np.eye, s.nocc)))
    r = p.solve_local(s)
    match = le.track(r, p.solve_local(u))
    expanded = le.track(p.solve(s), p.solve(u))
    assert_allclose(match.scores, expanded.scores, atol=1e-12, rtol=0.)
    with pytest.raises(ValueError, match='active MO basis'):
        le.track(r, replace(r, active_mo=-r.active_mo))
    with pytest.raises(ValueError, match='two reduced'):
        le.track(r, p.solve(s))


@pytest.mark.parametrize('spin', ['alpha', 'beta'])
def test_full_ea_ladders_in_distinct_frames(nh2, spin):
    # All holes of the same spin share a single ladder, even if each
    # supplied full virtual frame has a different orientation.
    a = le.pno_space(nh2, spin, sector='EA', cutoff=0.)
    p = ri.Problem(nh2, 'EA').prepare(a)
    assert a.size == a.sector_size
    assert len(p._op.data[5][2]) == 2
    x = np.random.default_rng(1901).normal(size=(3, a.size))
    ref = le.Problem(nh2, 'EA')
    for left in (False, True):
        assert_allclose(p.action(a, x, left=left), ref.action(a, x, left=left),
                        atol=2e-12, rtol=0)
    matrix = p.matrix(a)
    assert_allclose(p.diagonal(a), matrix.diagonal(), atol=2e-12, rtol=0)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_closed_shell_spin_reduction(water, sector):
    """An embedded doublet and its dual commute with the two actions."""
    from pyscf.cc import uccsd
    from electrolites import local_eom, local_eom_ri

    cc = DFUCCSD(water._scf.to_uhf(), frozen=water.frozen)
    cc.with_df = water.with_df
    cc.t1, cc.t2 = uccsd.amplitudes_from_rccsd(water.t1, water.t2)
    cc.converged, cc.e_hf, cc.e_corr = True, water.e_hf, water.e_corr
    no, nv = water.t1.shape
    restricted = local_eom_ri.Problem(water, sector)
    spinor = ri.Problem(cc, sector)
    a = local_eom.full_space(water, sector)
    x = np.random.default_rng(123).normal(size=(4, a.size))

    def embed(rows, left):
        values = []
        for row in rows:
            (q, _), (d, _, z, _) = local_eom._spin_amplitudes(sector, row, no, nv, left)
            if sector == 'IP':
                same = d[np.tril_indices(no, -1)]
            else:
                i, j = np.tril_indices(nv, -1)
                same = d[:, i, j]
            values.append(np.concatenate((q, same.ravel(), z.ravel())))
        return np.stack(values)

    assert_allclose(embed(x, True) @ embed(x, False).T, x @ x.T, atol=1e-11, rtol=0.)
    for left in (False, True):
        target = embed(restricted.action(a, x, left=left), left)
        for spin in ('alpha', 'beta'):
            b = le.full_space(cc, spin, sector=sector)
            got = spinor.action(b, embed(x, left), left=left)
            assert_allclose(got, target, atol=2e-12, rtol=0.)


def test_asymmetric_masks_and_single_hole(nh2):
    """Different active dimensions, with no beta same-spin IP pair."""
    c = DFUCCSD(nh2._scf, frozen=([0, 1, 2, 12], [0, 1, 2]))
    c.with_df = nh2.with_df
    c.run(conv_tol=1e-10, conv_tol_normt=1e-9)
    assert c.converged and c.nocc[1] == 1 and c.nmo[0] != c.nmo[1]
    for sector in ('IP', 'EA'):
        a = le.full_space(c, 'beta', sector=sector)
        v = np.random.default_rng(932).normal(size=(3, a.size))
        p, q = le.Problem(c, sector), ri.Problem(c, sector)
        for left in (False, True):
            assert_allclose(p.action(a, v, left=left), q.action(a, v, left=left),
                            atol=2e-12, rtol=0.)
            z = a.expand(v)
            assert_allclose(p._image(a, z, left), q._image(a, z, left), atol=2e-12, rtol=0.)


def test_radical_chain_archive():
    data = json.loads(local_ueom_ri.DATA.read_text())
    records = data['records']
    for spin in local_ueom_ri.SPINS:
        for sector in local_ueom_ri.SECTORS:
            for tag in ('limit', 'pno'):
                r = records[f'{tag}_{sector}_{spin}']
                assert max(r['replay_error']) < 1e-7
                if tag == 'limit':
                    assert max(map(abs, r['ri_delta'])) < 1e-4
                elif sector == 'EA':
                    assert r['full_residual'][-1] < 1e-3 and r['refine_error'] < 1e-7
            path = records[f'2_{sector}_{spin}_adaptive']
            assert path['dim'][0] < path['dim'][-1] < path['sector']
            assert all(path['accepted']) and min(path['score']) > .99
            assert max(path['residual'][-1]) <= .02 and max(path['check']) < 1e-8
            assert_allclose(path['energy'][-1], path['full'], atol=2e-4, rtol=0.)
            for n in local_ueom_ri.N:
                previous = 0
                for cut in local_ueom_ri.CUTOFFS:
                    key = f'{n}_{sector}_{spin}_{cut:g}'
                    row = records[key]
                    assert previous <= row['retained'] <= row['sector'] < row['full']
                    assert max(row['action_error']) < 2e-10
                    assert max(row['projected']) < 1e-8 and row['norm_error'] < 2e-10
                    assert data['timing'][key]['local']['payload'] > 0
                    previous = row['retained']
