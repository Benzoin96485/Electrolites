"""Spin-conserving neutral response and fixed-T left state in pair frames."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc import dfuccsd, eom_uccsd

from electrolites import local_uee_pair as ee, local_ueom_pair as pair
from electrolites import local_ueom_pair_dyson as dy
from electrolites._local_eom_space import _rotate
from electrolites._local_uee_pair_space import labels
from electrolites._local_ueom_pno import _ov_factors
from test_local_ueom import h5
from test_local_ueom_pair import refs, solver, source
from test_ueom_dyson import _cluster, _destroy, _exp_action, _hamiltonian

__all__ = ['h5', 'refs', 'solver', 'source']


def _reference(cc, scale):
    fit = dfuccsd.DFUCCSD(cc._scf)
    fit.with_df._cderi = np.linalg.cholesky(cc.mol.intor('int2e', aosym='s4')).T.copy()
    f, ov = _ov_factors(fit)
    rng = np.random.default_rng(341)
    o, v = zip(*(x.shape for x in cc.t1))
    u = tuple(np.linalg.qr(rng.normal(size=(n, n)))[0] for n in o)
    mask = np.ones((max(o),)*2, dtype=bool)
    blocks = {(i, j, s): np.eye(v[s]) for i, j in zip(*np.nonzero(mask)) for s in (0, 1)}
    d = [_rotate(scale*cc.t2[s+t], u[s], u[t]) for s, t in ((0, 0), (0, 1), (1, 1))]
    amp = {(s, t, i, j): d[s+t][i, j].copy() for s, t, i, j in labels(o)}
    singles = tuple(r.T @ x for r, x in zip(u, cc.t1))
    p = pair.PairReference(fit, u, blocks, amp, singles, mask, 'zero', 0., 0., f, ov)
    return replace(p, e_reference=p._energy())


@pytest.fixture(scope='module', params=(1., .8))
def model(h5, request):
    """Exact factorization with rotated spin LMOs. Scale T2 to violate stationarity."""
    c, scale = h5, request.param
    ref = _reference(c, scale)
    full = ee.Space.from_reference(ref, full=True)
    a, b = c.nocc
    no = a+b
    ca, cb = c.mo_coeff
    coeff = np.hstack((ca[:, :a], cb[:, :b], ca[:, a:], cb[:, b:]))
    spins = np.repeat([0, 1, 0, 1], [a, b, ca.shape[1]-a, cb.shape[1]-b])
    ops = [_destroy(i, len(spins)) for i in range(len(spins))]
    occ, vir = ops[:no], ops[no:]
    phi = np.zeros(1 << len(spins))
    phi[(1 << no)-1] = 1.
    h = _hamiltonian(c._scf, coeff, spins, ops)
    t = _cluster((c.t1, tuple(scale*x for x in c.t2)), spins, occ, vir)
    ket = _exp_action(t, phi, no)
    sigma = _exp_action(-t, h @ ket, no)
    assert_allclose(phi @ sigma + c.mol.energy_nuc(), ref.e_reference, atol=2e-13, rtol=0)
    excitations = [_cluster(c.vector_to_amplitudes(z), spins, occ, vir)
                   for z in full.expand(np.eye(full.size))]
    basis = np.column_stack([op @ phi for op in excitations])
    assert_allclose(basis.T @ basis, np.eye(full.size), atol=1e-14, rtol=0)
    m = _exp_action(-t, h @ _exp_action(t, basis, no), no)
    j = basis.T @ (m-np.column_stack([op @ sigma for op in excitations]))
    k = basis.T @ (m-(phi @ sigma)*basis)
    return SimpleNamespace(cc=c, ref=ref, full=full, scale=scale, phi=phi, t=t, ket=ket,
                           ops=ops, spins=spins, basis=basis, sigma=sigma, j=j, k=k, b=phi @ m)


def _truncate(space, cap=2):
    rng = np.random.default_rng(19)
    frames = {key: tuple(np.linalg.qr(rng.normal(size=(len(q), len(q))))[0][:, :cap]
                         for q in local) for key, local in space.frames.items()}
    return ee.Space(space.occupied, space.nvir, frames)


@pytest.mark.parametrize('limit', [False, True])
@pytest.mark.parametrize('mode', ['direct', 'projected'])
def test_explicit_commutator_and_bra(model, limit, mode):
    m = model
    p = ee.Problem(m.ref, tile=5, mode=mode)
    space = m.full if limit else _truncate(m.full)
    eye = np.eye(space.size)
    x = m.full.project(space, eye)
    assert_allclose(x @ x.T, eye, atol=1e-14, rtol=0)
    expected = x @ m.j @ x.T
    assert_allclose(p.action(space, eye), expected.T, atol=3e-13, rtol=0)
    assert_allclose(p.action(space, eye, left=True), expected, atol=3e-13, rtol=0)
    roots = p.solve(space, 2, method='dense', left=True, check_full=True)
    expected_e = np.sort(np.linalg.eigvals(expected).real)[:2]
    assert_allclose(roots.energies, expected_e, atol=5e-13, rtol=0)
    r, dual = roots.right @ x, roots.left @ x
    assert_allclose(dual @ r.T, np.eye(2), atol=1e-13, rtol=0)
    err = [np.linalg.norm(row @ mat-roots.energies[:, None]*row, axis=1)
           /np.linalg.norm(row, axis=1) for row, mat in ((r, m.j.T), (dual, m.j))]
    assert_allclose(roots.full_residual, np.maximum(*err), atol=3e-13, rtol=0)
    bra = dy.solve_lambda(m.ref, space, tol=1e-11, mode=mode)
    exact = np.linalg.solve(x @ m.k.T @ x.T, -x @ m.b)
    assert_allclose(bra.lam, exact, atol=4e-12, rtol=0)
    assert_allclose(bra.full_residual, np.linalg.norm(exact @ x @ m.k + m.b),
                    atol=5e-12, rtol=0)
    z = m.basis[:, :space.ns].T @ m.sigma
    assert_allclose(bra.singles_residual, np.linalg.norm(z), atol=3e-13, rtol=0)
    if m.scale == .8:
        assert np.linalg.norm(z) > 1e-4
        assert np.linalg.norm(exact @ expected+x @ m.b) > 1e-5
    elif limit:
        target = m.cc.amplitudes_to_vector(m.cc.l1, m.cc.l2)
        assert_allclose(space.expand(bra.lam), target, atol=1e-9, rtol=0)


def test_spin_actions_and_ground_singles(refs):
    bt, ref = refs
    op = eom_uccsd.EOMEESpinKeep(bt.cc)
    imds = op.make_imds()
    p = ee.Problem(ref, tile=19)
    cache = ee.Problem(ref, mode='projected', tile=19)
    for space in (p.local_space(), p.full_space()):
        r, dual = np.random.default_rng(217).normal(size=(2, 3, space.size))
        r[1, space.ns:] = dual[1, space.ns:] = 0.
        r[2, :space.ns] = dual[2, :space.ns] = 0.
        x = space.expand(r)
        assert_allclose(space.compress(x), r, atol=1e-13, rtol=0)
        target = space.compress(np.stack([op.matvec(row, imds) for row in x]))
        assert_allclose(p.action(space, r), target, atol=2e-12, rtol=0)
        assert_allclose(p.action(space, dual, left=True) @ r.T, dual @ target.T,
                        atol=2e-11, rtol=0)
        for rows, left in ((r, False), (dual, True)):
            assert_allclose(cache.action(space, rows, left=left),
                            p.action(space, rows, left=left), atol=2e-12, rtol=0)
    eris = bt.cc.ao2mo()
    updated = bt.cc.update_amps(bt.cc.t1, bt.cc.t2, eris)[0]
    for s, z in enumerate(dy._singles(p._h)):
        n, en = len(z), eris.mo_energy[s]
        expected = (updated[s]-bt.cc.t1[s])*(en[:n, None]-en[None, n:]-bt.cc.level_shift)
        assert_allclose(ref.occupied[s] @ z, expected, atol=1e-12, rtol=0)


def test_wedge_and_unlike_refinement(model):
    m = model
    p = ee.Problem(m.ref, mode='projected')
    empty = _truncate(m.full, 0)
    expected = np.sort(np.linalg.eigvals(m.j).real)[:2]
    assert empty.size == empty.ns < m.full.size
    initial = p.refine(empty, 2, target=1e-8, left=True, max_steps=0)
    assert not initial.converged and not initial.matches
    for start in (empty, _truncate(m.full, 1)):
        path = p.refine(start, 2, left=True, target=1e-8, add=1, coverage=.9)
        assert len(path.steps) >= 2 and path.converged
        assert len(path.matches) == len(path.steps)-1
        assert isinstance(path.warnings, tuple)
        assert_allclose(path.steps[-1].energies, expected, atol=2e-10, rtol=0)
        for earlier, later in zip(path.steps, path.steps[1:]):
            assert earlier.space.size < later.space.size
            x = later.space.project(earlier.space, earlier.right)
            assert_allclose(later.space.expand(x), earlier.space.expand(earlier.right),
                            atol=2e-13, rtol=0)
        bra = dy.refine_lambda(m.ref, start, target=1e-8, mode='projected', add=1,
                               warm_start=True, coverage=.95, max_steps=12)
        assert len(bra.steps) >= 2 and bra.converged
        final = bra.steps[-1]
        assert_allclose(m.full.project(final.space, final.lam),
                        np.linalg.solve(m.k.T, -m.b), atol=1e-8, rtol=0)


def test_validation(model):
    p = ee.Problem(model.ref, mode='projected', cache_mb=1e-6)
    space = model.full
    with pytest.raises(MemoryError, match='budget'):
        p.prepare(space)
    p = ee.Problem(model.ref)
    with pytest.raises(ValueError, match='expected a vector'):
        p.action(space, np.ones(space.size+1))
    with pytest.raises(ValueError, match='occupied frame'):
        p.prepare(ee.Space(tuple(-u for u in space.occupied), space.nvir, space.frames))
    with pytest.raises(ValueError, match='coverage'):
        p.refine(space, target=1e-7, coverage=0)
    with pytest.raises(ValueError, match='max_steps'):
        dy.refine_lambda(model.ref, target=1e-7, max_steps=0)
    with pytest.raises(RuntimeError, match='residual'):
        dy.solve_lambda(model.ref, max_cycle=1)
    with pytest.raises(RuntimeError, match='residual'):
        p.solve(space, 2, max_cycle=1)
    with pytest.raises(ValueError, match='projected'):
        ee.Problem(model.ref, backend='gpu')
    assert p.cache_bytes == 0
