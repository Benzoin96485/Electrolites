"""Fixed-T pair Lambda and Dyson checks independent of the strip algebra."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import ccsd_lambda
import pytest
from scipy.linalg import expm

from electrolites import local_eom as le, local_eom_pair as pair, local_ee_pair as ee
from electrolites import local_eom_pair_dyson as dy
from test_local_ee_pair import _model
from test_local_eom import water
from test_local_eom_pair import solver, refs, _random_space
from test_steom import fock_space
from test_ueom_dyson import _state

__all__ = ['fock_space', 'water', 'solver', 'refs']


@pytest.mark.parametrize('scale', [1., .8])
@pytest.mark.parametrize('local', [False, True])
def test_determinants(fock_space, scale, local):
    """Explicit H4 Fock space, including deliberate nonstationarity."""
    c, a, hbar, ref = fock_space
    o, v = c.t1.shape
    model, hbar, t, _, operator = _model(c, scale, a, hbar)
    allowed = [[0], [0, 1], [0, 1], [1]] if local else [[0, 1]]*4
    domains = le.LocalSpace('IP', np.eye(o), tuple(np.eye(v)[:, p] for p in allowed))
    space = ee.Space(domains)
    bra = dy.solve_lambda(model, space, tol=1e-11)
    ops = np.array([operator(z) for z in space.expand(np.eye(space.size))])
    b = (ops @ ref).T
    energy = ref @ hbar @ ref
    matrix = b.T @ (hbar @ b-energy*b)
    source = ref @ hbar @ b
    lam = np.linalg.solve(matrix.T, -source)
    assert_allclose(bra.lam, lam, atol=1e-11, rtol=0.)
    assert bra.projected_residual < 1e-11
    full = ee.Space(model.full_space('IP'))
    all_b = np.array([operator(z) @ ref for z in full.expand(np.eye(full.size))]).T
    residual = (ref+b @ lam) @ (hbar @ all_b-energy*all_b)
    assert_allclose(bra.full_residual, np.linalg.norm(residual), atol=1e-11, rtol=0.)
    if local:
        assert bra.full_residual > .01
    if scale < 1.:
        jac = b.T @ (hbar @ b-(ops @ (hbar @ ref)).T)
        assert bra.singles_residual > 1e-5
        assert np.linalg.norm(lam @ jac+source) > 1e-5

    spins = np.tile((0, 1), c.nmo)
    occ, vir = a[:2*o], a[2*o:]
    f, inv = expm(t), expm(-t)
    ground_left, ground_right = inv.T @ (ref+b @ lam), f @ ref
    for sector in ('IP', 'EA'):
        problem = pair.Problem(model, sector)
        sp = domains if sector == 'IP' else le.LocalSpace('EA', np.eye(o), domains.blocks[::o+1])
        roots = problem.solve_local(sp, 2, method='dense')
        d = dy.orbitals(bra, roots)
        eom = le.Problem(c, sector).eom
        charged = np.column_stack([_state(sector, eom, spins, row, ref, occ, vir)
                                   for row in sp.expand(np.eye(sp.size))])
        dual = np.linalg.solve(charged.T @ charged, charged.T)
        field = a[::2] if sector == 'IP' else [op.T for op in a[::2]]
        x = roots.left @ dual @ inv @ np.column_stack([op @ ground_right for op in field])
        y = roots.right @ (f @ charged).T @ np.column_stack([op @ ground_left for op in field])
        assert_allclose(d.charged_mo, x, atol=1e-11, rtol=0.)
        assert_allclose(d.ground_mo, y, atol=1e-11, rtol=0.)


def test_frozen_rotated(refs):
    """Independent full-active PySCF bra in the canonical orbital basis."""
    dense, ref = refs
    dense.cc.conv_tol_normt = 1e-11
    le._lambda(dense.cc, False)
    bra = dy.solve_lambda(ref, ee.Space(ref.full_space('IP')), mode='projected', tol=1e-10)
    assert bra.full_residual < 1e-10
    assert_allclose(bra.space.expand(bra.lam),
                    dense.cc.amplitudes_to_vector(dense.cc.l1, dense.cc.l2),
                    atol=1e-9, rtol=0.)
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector, mode='projected')
        for sp in (ref.local_space(sector), _random_space(ref, sector)):
            z = p.solve_local(sp, 2, method='dense')
            d = dy.orbitals(bra, z, batch=1)
            target = le._dyson(dense.cc, sector, sp.expand(z.right), sp.expand(z.left))
            for name in ('charged_mo', 'ground_mo', 'charged_ao', 'ground_ao',
                         'residue', 'pole_strength'):
                assert_allclose(getattr(d, name), getattr(target, name), atol=1e-9, rtol=0.)
            for x in (d.charged_mo, d.ground_mo):
                assert_allclose(x[:, 0], 0., atol=0.)
            expanded = p.solve(sp, 2, method='dense', dyson=bra)
            assert_allclose(expanded.dyson.residue, d.residue, atol=1e-10, rtol=0.)
            assert_allclose(expanded.dyson.pole_strength, d.pole_strength, atol=1e-10, rtol=0.)


def test_projected_pyscf_residual(refs):
    """Unprecondition a conventional Lambda update in arbitrary pair frames."""
    dense, ref = refs
    c = dense.cc
    space = ee.Space(_random_space(ref, 'IP'))
    full = ee.Space(ref.full_space('IP'))
    bra = dy.solve_lambda(ref, space, tol=1e-10, mode='projected')
    row = space.expand(bra.lam)
    left = c.vector_to_amplitudes(row)
    eris = c.ao2mo()
    h = ccsd_lambda.make_intermediates(c, c.t1, c.t2, eris)
    update = ccsd_lambda.update_lambda(c, c.t1, c.t2, *left, eris, h)
    n = c.nocc
    eps = eris.mo_energy
    d = eps[:n, None]-eps[None, n:]-c.level_shift
    den = c.amplitudes_to_vector(d, d[:, None, :, None]+d[None, :, None, :])
    residual = den*(c.amplitudes_to_vector(*update)-row)
    for sp, err in ((space, bra.projected_residual), (full, bra.full_residual)):
        actual = np.linalg.norm(sp.metric(sp.compress(residual)))
        assert_allclose(actual, err, atol=1e-11, rtol=0.)
    assert bra.full_residual > .01


def test_streamed_and_refined(solver, monkeypatch):
    """Start from singles only, never materialize global doubles or Jacobians."""
    ref = pair.from_dlpno(solver)
    n, v = ref.singles.shape
    full = ee.Space(ref.full_space('IP'))
    zero = ee.Space(le.LocalSpace('IP', ref.occupied, tuple(q[:, :0] for q in ref.blocks)))
    target = dy.solve_lambda(ref, full, mode='projected', tol=1e-10)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected tensor expansion or fallback')

    def guard(function):
        def checked(*args, **kwargs):
            out = function(*args, **kwargs)
            if getattr(out, 'ndim', 0) == 4:
                assert sorted(out.shape) != sorted([n, n, v, v])
            return out
        return checked

    for owner, names in ((le, ['back_transform']), (le.LocalSpace, ['expand', 'compress']),
                         (ee.Space, ['expand', 'compress']), (le.Problem, ['matrix']),
                         (type(ref.cc), ['init_amps', 'ao2mo', 'solve_lambda'])):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    for name in ('empty', 'zeros', 'einsum', 'stack'):
        monkeypatch.setattr(np, name, guard(getattr(np, name)))
    path = dy.refine_lambda(ref, zero, mode='projected', target=1e-8, max_steps=4, add=4)
    assert path.converged and 2 < len(path.steps) <= 4
    assert path.steps[0].space.size == n*v and path.steps[0].full_residual > .01
    assert all(x.projected_residual < 1e-9 for x in path.steps)
    end = path.steps[-1]
    assert_allclose(full.project(end.space, end.lam), target.lam, atol=1e-9, rtol=0.)
    local = dy.solve_lambda(ref, check_full=False)
    assert local.full_residual is None
    assert not dy.refine_lambda(ref, target=1e-10, max_steps=1).converged
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector)
        roots = p.solve_local(ref.local_space(sector), 2, method='davidson')
        d1 = dy.orbitals(local, roots)
        d2 = dy.orbitals(end, roots)
        assert_allclose(d1.charged_ao, d2.charged_ao, atol=1e-12)
        assert np.linalg.norm(d1.ground_ao-d2.ground_ao) > 1e-5
        assert_allclose(d2.residue, dy.orbitals(target, roots).residue, atol=1e-9, rtol=0.)
    assert ref.cc.t1 is ref.cc.t2 is ref.cc.l1 is ref.cc.l2 is None


def test_guards(solver):
    ref = pair.from_dlpno(solver, missing='zero')
    p = pair.Problem(ref, 'IP')
    s = ref.local_space('IP')
    a = dy.solve_lambda(ref, mode='projected')
    r = p.solve_local(s, method='dense')
    with pytest.raises(ValueError, match='Lambda'):
        p.solve(s, dyson=replace(a, reference=replace(ref)))
    with pytest.raises(ValueError, match='same pair'):
        dy.orbitals(a, replace(r, e_reference=r.e_reference-.1))
    with pytest.raises(TypeError, match='Lambda'):
        dy.orbitals(None, r)
    with pytest.raises(TypeError, match='restricted'):
        dy.orbitals(a, None)
    with pytest.raises(ValueError, match='batch'):
        dy.orbitals(a, r, batch=0)
    with pytest.raises(ValueError, match='spin'):
        dy.solve_lambda(ref, ee.Space(s, triplet=True))
    with pytest.raises(MemoryError, match='budget'):
        dy.solve_lambda(ref, mode='projected', cache_mb=1e-7)
    with pytest.raises(RuntimeError, match='Lambda'):
        dy.solve_lambda(ref, max_cycle=1)
    for name, bad in dict(tol=0., coverage=np.nan, add=0, max_steps=False,
                          max_cycle=0, target=np.inf).items():
        with pytest.raises(ValueError, match=name):
            dy.refine_lambda(ref, **{'target': 1e-5, name: bad})
