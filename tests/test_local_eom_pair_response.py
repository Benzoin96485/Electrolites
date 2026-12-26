"""Explicit Schur correction checks for a fixed nonstationary RHF T."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import null_space

from electrolites import local_eom as le, local_ee_pair as ee, local_eom_pair as pair
from electrolites import local_eom_pair_dyson as dy, local_eom_pair_response as response
from electrolites._local_eom_pair_lambda import Response
from test_local_ee_pair import _model
from test_local_eom import water, _rotation
from test_local_eom_pair import solver, refs, _random_space
from test_steom import fock_space

__all__ = ['water', 'solver', 'refs', 'fock_space']


def _fock(c, f, space, full):
    """Construct the split one-body operator in original MO coordinates."""
    n, v = c.t1.shape
    output = []
    for row in full.expand(np.eye(full.size)):
        _, x = c.vector_to_amplitudes(row)
        y = np.empty_like(x)
        for i, j in np.ndindex(n, n):
            q = space.domains.blocks[n*i+j]
            p = q @ q.T
            r = np.eye(v)-p
            w = p @ f[n:, n:] @ p+r @ f[n:, n:] @ r
            y[i, j] = w @ x[i, j]+x[i, j] @ w-(f[i, i]+f[j, j])*x[i, j]
        output.append(c.amplitudes_to_vector(np.zeros((n, v)), y))
    return full.compress(np.stack(output)).T


@pytest.mark.parametrize('kind', ['mixed', 'missing'])
def test_explicit_operator(fock_space, kind):
    c, a, hbar, ref = fock_space
    model, hbar, _, _, op = _model(c, .8, a, hbar)
    full = ee.Space(model.full_space('IP'))
    q = _rotation(.37)[:, :1]
    r = q if kind == 'mixed' else q[:, :0]
    sp = ee.Space(le.LocalSpace('IP', np.eye(2), (q, r, -r, np.eye(2))))
    bra = dy.solve_lambda(model, sp, tol=1e-12)
    # Build a determinant bra operator, then impose the same model
    # approximation only in the complement of the chosen projection.
    b = np.array([op(x) @ ref for x in full.expand(np.eye(full.size))]).T
    k = np.linalg.solve(b.T @ b, b.T @ (hbar @ b-(ref @ hbar @ ref)*b))
    source = ref @ hbar @ b
    p = full.project(sp, np.eye(sp.size)).T
    q = null_space(p.T)
    dual = np.linalg.solve(p.T @ k.T @ p, -p.T @ source)
    assert_allclose(dual, sp.metric(bra.lam), atol=1e-11, rtol=0.)
    res = k.T @ p @ dual+source
    f = _fock(c, model._fock, sp, full)
    u = -q @ np.linalg.solve(q.T @ f @ q, q.T @ res)
    w = -np.linalg.solve(p.T @ k.T @ p, p.T @ k.T @ u)
    assert_allclose(p.T @ (k.T @ (p @ w+u)), 0., atol=1e-12)
    roots = [pair.Problem(model, sec).solve_local(model.full_space(sec), 2)
             for sec in ('IP', 'EA')]
    for mode in ('direct', 'projected'):
        data = response.estimate(bra, *roots, mode=mode, tol=1e-12, batch=1)
        both = response.solve(model, *roots, space=sp, mode=mode, tol=1e-12)
        assert_allclose(both.bra.lam, bra.lam, atol=1e-11, rtol=0.)
        assert_allclose(both.bra.full_residual, data.full_residual, atol=1e-11, rtol=0.)
        for a1, a2 in zip(data.shifts, both.shifts):
            assert_allclose(a1.corrected.residue, a2.corrected.residue, atol=1e-11, rtol=0.)
        assert_allclose(data.full_residual, np.linalg.norm(res), atol=1e-11, rtol=0.)
        assert_allclose(data.external_dual_norm, np.linalg.norm(u), atol=1e-11, rtol=0.)
        assert_allclose(data.induced_dual_norm, np.linalg.norm(w), atol=1e-11, rtol=0.)
        assert_allclose(data.minimum_gap, np.linalg.eigvalsh(q.T @ f @ q)[0], atol=1e-11)
        assert data.response_residual < 1e-12
        for z, item in zip(roots, data.shifts):
            def orbitals(x):
                trial = replace(bra, space=full, lam=full.metric(p @ dual+x, inverse=True))
                return dy.orbitals(trial, z)
            bare = orbitals(u)
            total = orbitals(u+p @ w)
            assert_allclose(item.external_mo, bare.ground_mo-item.original.ground_mo,
                            atol=1e-11, rtol=0.)
            assert_allclose(item.induced_mo, total.ground_mo-bare.ground_mo,
                            atol=1e-11, rtol=0.)
            assert_allclose(item.corrected.ground_ao, total.ground_ao, atol=1e-11, rtol=0.)
            assert_allclose(item.residue_shift, total.residue-item.original.residue,
                            atol=1e-11, rtol=0.)


def test_response_adjoint_rotations(refs):
    _, ref = refs
    p = ee.Problem(ref)
    sp, full = ee.Space(_random_space(ref, 'IP')), p.full_space()
    x = np.random.default_rng(719).normal(size=full.size)
    x[:full.ns] = 0.
    singles = dy._singles(p._h)
    collect = Response(p._h, sp, singles)
    for (i, j), block in full._split(x[None])[1].items():
        collect.accumulate(i, j, block[0])
    target = p.action(full, x, left=True)
    target[:sp.ns] += dy._disconnected(full, x[None], singles)[0]
    assert_allclose(collect.finish(), sp.project(full, target), rtol=0., atol=1e-11)


def test_adaptive_and_limits(solver, monkeypatch):
    ref = pair.from_dlpno(solver)
    s = ref.local_space('EA')
    p = pair.Problem(ref, 'EA', mode='projected')
    roots = p.solve_local(s, 2, method='dense')
    expanded = p.solve(s, 2, method='dense')
    opts = dict(add=3, coverage=.87, max_steps=3, target=1e-8,
                weight='amplitude', mode='projected', tol=1e-10)
    a = dy.refine_lambda(ref, **opts)
    b = dy.refine_lambda(ref, **opts, warm_start=True)
    assert len(a.steps) == len(b.steps) == 3
    for x, y in zip(a.steps, b.steps):
        assert x.matvecs > 0 and y.matvecs > 0
        assert x.space.size == y.space.size
        assert_allclose(x.lam, x.space.project(y.space, y.lam), atol=1e-9, rtol=0.)
    bra = b.steps[-1]
    check = response.estimate(bra, expanded, mode='projected')
    full = dy.solve_lambda(ref, ee.Space(ref.full_space('IP')), mode='projected')
    total = response.estimate(full, roots, mode='projected')
    assert np.isinf(total.minimum_gap)
    assert total.external_dual_norm == total.induced_dual_norm == 0.
    assert_allclose(total.shifts[0].residue_shift, 0., atol=1e-14)

    def forbidden(*args, **kwargs):
        raise AssertionError('global expansion or canonical response')

    for owner, names in ((le, ['back_transform']), (le.LocalSpace, ['expand', 'compress']),
                         (ee.Space, ['expand', 'compress']), (le.Problem, ['matrix']),
                         (type(ref.cc), ['init_amps', 'ao2mo', 'solve_lambda'])):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    result = response.estimate(bra, roots, mode='projected')
    assert_allclose(check.shifts[0].residue_shift, result.shifts[0].residue_shift, atol=1e-11)
    assert_allclose(result.shifts[0].corrected.ground_mo[:, 0], 0., atol=0.)
    assert ref.cc.l2 is ref.cc.t2 is None


def test_guardrails(solver):
    ref = pair.from_dlpno(solver)
    bra = dy.solve_lambda(ref, mode='projected')
    s = ref.local_space('IP')
    roots = pair.Problem(ref, 'IP').solve_local(s, 2, method='dense')
    with pytest.raises(RuntimeError, match='Lambda external gap'):
        response.estimate(bra, roots, min_gap=100)
    with pytest.raises(ValueError, match='min_gap'):
        response.estimate(bra, roots, min_gap=-.1)
    with pytest.raises(ValueError, match='provide'):
        response.estimate(bra)
    with pytest.raises(ValueError, match='provide'):
        response.solve(ref)
    with pytest.raises(TypeError, match='Lambda'):
        response.estimate(None, roots)
    for key in ('weight', 'warm_start'):
        with pytest.raises(ValueError, match=key):
            dy.refine_lambda(ref, target=1e-5, **{key: 'bad'})
    close = replace(roots, energies=np.ones(2))
    assert 'degenerate' in response.estimate(bra, close, mode='projected').warnings[0]


def test_response_archive():
    import json
    from benchmarks.local_eom_pair_response import DATA
    rows = json.loads(DATA.read_text())
    for name in ('water', 'dimer'):
        record = rows[name]
        for key in ('residual', 'amplitude', 'warm'):
            path = record[key]
            assert not path['converged']
            assert len(path['steps']) == 4
            assert all(x['projected'] < 1e-9 for x in path['steps'])
        for k in ('IP', 'EA'):
            target = np.array(record[k]['exact'])
            for trial in (record['initial'], record['residual']['final'],
                          record['amplitude']['final']):
                assert trial['residual'] < 1e-9 and trial['minimum_gap'] > .01
                result = trial[k]
                for method in ('raw', 'external', 'response'):
                    err = np.max(abs(target-result[method]))
                    assert_allclose(err, result[method+'_error'], atol=2e-11, rtol=1e-5)
                assert result['response_mo'] < result['raw_mo']
            cold = record['amplitude']['steps']
            warm = record['warm']['steps']
            assert_allclose([x[k]['raw'] for x in cold],
                            [x[k]['raw'] for x in warm], atol=1e-8, rtol=0.)
            assert record['amplitude']['final'][k]['response_error'] < 3e-5
    water = rows['water']['initial']['EA']
    assert water['external_error'] > water['raw_error']
