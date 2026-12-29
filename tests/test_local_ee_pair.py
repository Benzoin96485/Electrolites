"""Independent determinants, physical projections and full-space EE limits."""
from copy import copy
from dataclasses import replace
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import ccsd, eom_rccsd
import pytest
from scipy.linalg import expm

from electrolites import bt_eom as bt, local_eom as le
from electrolites import local_eom_pair as pair, local_ee_pair as ee
import test_local_eom
from test_local_eom import _dlpno
import test_local_eom_pair
from test_local_eom_pair import _random_space
from test_local_steom_pair import _exact
import test_steom

# Reuse the module-scoped pytest fixtures.
water = test_local_eom.water
solver = test_local_eom_pair.solver
refs = test_local_eom_pair.refs
fock_space = test_steom.fock_space


def _model(c, scale, a, hbar):
    o, v = c.t1.shape
    n = o+v
    op = [[sum(a[2*p+s].T @ a[2*q+s] for s in (0, 1)) for q in range(n)] for p in range(n)]
    ov = np.array([[op[o+b][i] for b in range(v)] for i in range(o)])

    def operator(u):
        x, y = ccsd.vector_to_amplitudes(u, n, o)
        return (np.einsum('ia,iaxy->xy', x, ov)
                + .5*np.einsum('ijab,iaxy,jbyz->xz', y, ov, ov, optimize=True))

    t = operator(c.amplitudes_to_vector(c.t1, c.t2))
    hbar = expm((1-scale)*t) @ hbar @ expm((scale-1)*t)
    z = copy(c)
    z.t1, z.t2 = scale*c.t1, scale*c.t2
    z.e_corr = z.energy(z.t1, z.t2)
    return _exact(z), hbar, scale*t, op, operator


@pytest.mark.parametrize('scale', [1., .8])
@pytest.mark.parametrize('local', [False, True])
def test_determinants(fock_space, scale, local):
    """Spin-orbital commutator and each dipole density element in active H4."""
    c, a, hbar, ref = fock_space
    o, v = c.t1.shape
    model, hbar, t, op, operator = _model(c, scale, a, hbar)
    allowed = [[0], [0, 1], [0, 1], [1]] if local else [[0, 1]]*4
    domains = le.LocalSpace('IP', np.eye(o), tuple(np.eye(v)[:, p] for p in allowed))
    space = ee.Space(domains)
    p = ee.Problem(model)
    r = p.solve(space, 3, method='dense', tol=1e-10, properties='fixed_t', check_full=True)
    x = r.absorption
    rows = np.eye(space.size)
    ops = np.array([operator(z) for z in space.expand(rows)])
    b = (ops @ ref).T
    metric = b.T @ b
    jac = b.T @ (hbar @ b-(ops @ (hbar @ ref)).T)
    assert_allclose(metric, space.metric(rows), atol=1e-13)
    assert_allclose(metric @ p.action(space, rows).T, jac, atol=1e-11, rtol=0.)
    assert_allclose(x.left @ jac, r.energies[:, None]*(x.left @ metric), atol=1e-10)
    assert_allclose(x.left @ metric @ r.right.T, np.eye(3), atol=1e-10)
    assert_allclose(x.lam @ jac, -(ref @ hbar @ b), atol=1e-10)
    if scale < 1.:
        assert x.singles_residual > 1e-5
    if local:
        assert max(r.full_residual) > .01
    else:
        assert max(r.full_residual) < 1e-10

    l0, lk = (ref+b @ x.lam) @ expm(-t), (x.left @ b.T) @ expm(-t)
    r0, rk = expm(t) @ ref, expm(t) @ (ref[:, None]*x.r0+b @ r.right.T)
    assert_allclose(l0 @ rk, 0., atol=1e-10)
    for i, j in np.ndindex(o+v, o+v):
        assert_allclose(x.dm_0k[:, i, j], l0 @ op[j][i] @ rk, atol=1e-10)
        assert_allclose(x.dm_k0[:, i, j], lk @ op[j][i] @ r0, atol=1e-10)

    # Include all spin components without assuming the triplet equations.
    holes, particles = range(2*o), range(2*o, len(a))
    ops = [a[m].T @ a[i] for i in holes for m in particles]
    ops += [a[m].T @ a[k].T @ a[j] @ a[i] for i, j in combinations(holes, 2)
            for m, k in combinations(particles, 2)
            if {m//2-o, k//2-o} <= set(allowed[(i//2)*o+j//2])]
    b = (np.asarray(ops) @ ref).T
    all_e = np.linalg.eigvals(b.T @ (hbar @ b-(np.asarray(ops) @ (hbar @ ref)).T))
    q = ee.Problem(model, triplet=True, mode='projected')
    triplets = q.solve(ee.Space(domains, True), 3, left=True, tol=1e-10)
    for energy in triplets.energies:
        assert np.count_nonzero(abs(all_e-energy) < 1e-10) == 3
    for energy in r.energies:
        assert np.count_nonzero(abs(all_e-energy) < 1e-10) == 1


@pytest.mark.parametrize('triplet', [False, True])
def test_random_and_rotated(refs, triplet):
    dense, ref = refs
    eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(dense.cc)
    h = eom.make_imds()
    cpu = ee.Problem(ref, triplet=triplet, tile=3)
    fast = ee.Problem(ref, triplet=triplet, mode='projected', tile=5)
    rng = np.random.default_rng(3791)
    for space in (cpu.local_space(), cpu.full_space(), ee.Space(_random_space(ref, 'IP'), triplet)):
        x, y = rng.normal(size=(2, 3, space.size))
        packed = space.expand(x)
        assert packed.shape[1] == eom.vector_size()
        assert_allclose(space.compress(packed), x, atol=1e-12)
        assert_allclose(space.metric(space.metric(x), inverse=True), x, atol=1e-12)
        if triplet:
            bad = packed[0].copy()
            bad[-1] = 1.
            with pytest.raises(ValueError, match='diagonal'):
                space.compress(bad)
        exact = space.compress(np.stack([eom.matvec(t, h) for t in packed]))
        for problem in (cpu, fast):
            z = problem.action(space, x)
            assert_allclose(z, exact, atol=1e-11, rtol=0.)
            adjoint = problem.action(space, y, left=True)
            assert_allclose(y @ exact.T, adjoint @ x.T, atol=1e-10, rtol=0.)
        assert_allclose(cpu.action(space, y[0], left=True), adjoint[0], atol=1e-11)
        assert cpu.cache_bytes == 0 and fast.cache_bytes > 0


@pytest.mark.parametrize('triplet', [False, True])
def test_omitted_and_refinement(solver, triplet):
    ref = pair.from_dlpno(solver, missing='zero')
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    local = p.local_space()
    empty = le.LocalSpace('IP', ref.occupied, tuple(q[:, :0] for q in ref.blocks))
    path = p.refine(ee.Space(empty, triplet), 2, left=True, target=1e-7,
                    add=4, max_steps=3, tol=1e-9)
    assert path.converged and len(path.steps) > 1
    assert path.steps[0].space.size < local.size
    assert path.steps[0].full_residual.max() > .1
    full = p.full_space()
    for roots in path.steps:
        errors = []
        for left, rows in ((False, roots.right), (True, roots.left)):
            x = full.compress(roots.space.expand(rows))
            y = p.action(full, x, left=left)-roots.energies[:, None]*x
            errors.append(np.linalg.norm(y, axis=1)/np.linalg.norm(x, axis=1))
        assert_allclose(np.maximum(*errors), roots.full_residual, atol=1e-10, rtol=0.)
    step = p.refine(local, 1, target=1e-7, max_steps=0)
    assert len(step.steps) == 1 and not step.converged


@pytest.mark.parametrize('triplet', [False, True])
def test_bt_limit(refs, triplet):
    dense, ref = refs
    p = ee.Problem(ref, triplet=triplet, mode='projected')
    space = p.full_space()
    opts = dict(tol=1e-8, properties=False if triplet else 'fixed_t')
    expected = bt.kernel(dense, 3, triplet=triplet, **opts)
    r = p.solve(space, 3, left=True, check_full=True, **opts)
    assert_allclose(r.energies, expected.energies, atol=1e-8, rtol=0.)
    assert_allclose(r.singles_weight, expected.singles_weight, atol=1e-7, rtol=0.)
    assert_allclose(r.total_energies, expected.total_energies, atol=1e-8, rtol=0.)
    assert_allclose(r.left @ r.right.T, np.eye(3), atol=1e-7)
    assert_allclose(r.projected_residual, r.full_residual, atol=1e-10)
    if not triplet:
        x, y = r.absorption, expected.absorption
        assert_allclose(x.f, y.f, atol=1e-7, rtol=0.)
        assert_allclose(x.singles_residual, y.singles_residual, atol=1e-10, rtol=0.)
        assert_allclose(space.expand(x.lam), y.lam, atol=1e-8, rtol=0.)
        for dm in (x.dm_0k, x.dm_k0):
            assert_allclose(dm.trace(axis1=1, axis2=2), 0., atol=1e-10)
        assert x.lambda_residual < 1e-9


def test_no_lift_or_full_intermediates(solver, monkeypatch):
    from electrolites import _local_eom_pno, _local_eom_space, _local_ee_pair_projected

    ref = pair.from_dlpno(solver, missing='zero')
    n, v = ref.singles.shape
    control = ee.Problem(ref, mode='projected')
    sp = control.local_space()
    expected = control.solve(sp, 2, method='dense', properties='fixed_t')

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected global or retained-matrix assembly')

    def guard(func):
        def checked(*args, **kwargs):
            out = func(*args, **kwargs)
            if getattr(out, 'ndim', 0) == 4:
                assert sorted(out.shape) not in ([n, n, v, v], [n, v, v, v], [v]*4)
            return out
        return checked

    for owner, names in [(_local_eom_pno, ['_reference_eris', '_rotate', 'back_transform']),
                         (_local_eom_space, ['_rotate']), (le, ['back_transform']),
                         (ee.Space, ['expand', 'compress']), (eom_rccsd, ['_IMDS']),
                         (type(ref.cc), ['ao2mo', 'init_amps']),
                         (_local_ee_pair_projected, ['_build'])]:
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    for name in ('empty', 'zeros', 'einsum', 'stack'):
        monkeypatch.setattr(np, name, guard(getattr(np, name)))
    direct = ee.Problem(ref, tile=3)
    y = direct.solve(sp, 2, properties='fixed_t', check_full=True)
    assert_allclose(y.energies, expected.energies, atol=1e-8, rtol=0.)
    assert_allclose(y.absorption.f, expected.absorption.f, atol=1e-7, rtol=0.)
    assert direct.cache_bytes == 0 and ref.cc.t2 is None


def test_dfccsd_limit(water):
    from benchmarks.local_ee_pair_roots import exact
    s = _dlpno(water, T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
               T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PNO=0., F_CUT=0.,
               T_CUT_CLMO=0., T_CUT_CPAO=0.)
    ref = pair.from_dlpno(s)
    for triplet in (False, True):
        p = ee.Problem(ref, triplet=triplet, mode='projected')
        sp = p.local_space()
        assert sp.size == sp.full_size
        y = p.solve(sp, 2, properties=False if triplet else 'fixed_t', check_full=True)
        canonical = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(water)
        # The two lowest diagonal guesses in PySCF 2.13 miss the second
        # singlet. Diagonalize the complete independent physical matrix.
        w, _, err, _ = exact(canonical, triplet, canonical.make_imds())
        assert err.max() < 1e-10
        assert_allclose(y.energies, w[:2], atol=1e-7, rtol=0.)
        expanded = bt.kernel(le.back_transform(s), 2, triplet=triplet)
        assert_allclose(expanded.energies, w[:2], atol=1e-7, rtol=0.)
        assert y.full_residual.max() < 1e-8
        if not triplet:
            water.solve_lambda()
            lam = water.amplitudes_to_vector(water.l1, water.l2)
            assert_allclose(sp.expand(y.absorption.lam), lam, atol=1e-7, rtol=0.)


def test_invalid(solver):
    ref = pair.from_dlpno(solver)
    p = ee.Problem(ref, mode='projected')
    sp = p.local_space()
    with pytest.raises(ValueError, match='ordered pair'):
        ee.Space(ref.local_space('EA'))
    with pytest.raises(MemoryError, match='budget'):
        ee.Problem(ref, mode='projected', cache_mb=1e-5).prepare(sp)
    with pytest.raises(ValueError, match='ground occupied'):
        p.prepare(ee.Space(replace(sp.domains, occupied=np.eye(sp.nocc))))
    with pytest.raises(ValueError, match='incompatible'):
        p.prepare(ee.Space(sp.domains, True))
    with pytest.raises(ValueError, match='length'):
        p.action(sp, np.zeros(sp.size+1))
    with pytest.raises(ValueError, match='nroots'):
        p.solve(sp, sp.size+1)
    with pytest.raises(ValueError, match='fixed_t'):
        p.solve(sp, properties=True)
    with pytest.raises(NotImplementedError, match='singlets'):
        t = ee.Problem(ref, triplet=True)
        t.solve(t.local_space(), properties='fixed_t')
    with pytest.raises(ValueError, match='target'):
        p.refine(sp, target=-.01)
    with pytest.raises(RuntimeError, match='residuals'):
        p.solve(sp, max_cycle=1)
