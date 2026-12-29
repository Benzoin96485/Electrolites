"""Independent determinant checks of spin-pair Lambda response and observables."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc import eom_uccsd
from scipy.linalg import null_space

from electrolites import local_uee_pair as ee, local_ueom_pair as pair
from electrolites import local_ueom_pair_dyson as dy
from electrolites import local_ueom_pair_response as response
from electrolites._local_ueom_pair_lambda import FockModel, Response
from test_local_uee_pair import _truncate, h5, model
from test_local_uee_pair_external import _matrix
from test_local_uee_pair_density import _field
from test_ueom_dyson import _exp_action, _state
from test_local_ueom_pair_dyson import _space
from test_local_ueom_pair import refs, solver, source

__all__ = ['h5', 'model', 'refs', 'solver', 'source']


def _frames(sp, cap=2):
    """Drop one block of each spin class. Rotate and truncate the others."""
    frames = _truncate(sp, cap).frames
    seen = set()
    for key, values in frames.items():
        if key[:2] not in seen:
            frames[key] = tuple(v[:, :0] for v in values)
            seen.add(key[:2])
    return ee.Space(sp.occupied, sp.nvir, frames)


def _check_response(ref, sp, exact=None):
    p = ee.Problem(ref, tile=7)
    full = p.full_space()
    y = np.random.default_rng(319).normal(size=full.size)
    y[:full.ns] = 0.
    singles = dy._singles(p._h)
    obj = Response(p._h, sp, singles, p.tile)
    for key, z in full._split(y[None])[1].items():
        obj.accumulate(key, z[0])
    if exact is None:
        targets = p.action(full, y, left=True)
        a = dy._disconnected(full, y[None], singles)
        dx = np.empty((1, sp.ns))
        sp._put_singles(dx, a)
        targets[:sp.ns] += dx[0]
    else:
        targets = exact.T @ y
    assert_allclose(obj.finish(), sp.project(full, targets), atol=2e-11, rtol=0.)


def test_explicit_spin_adjoint(model):
    for sp in (model.full, _frames(model.full), _truncate(model.full, 1)):
        _check_response(model.ref, sp, model.k)


def test_rotated_panels(refs):
    _, ref = refs
    sp = ee.Space.from_reference(ref)
    _check_response(ref, sp)
    _check_response(ref, _frames(sp, cap=3))


def _direct(m, sp):
    a = m.full.project(sp, np.eye(sp.size)).T
    q = null_space(a.T)
    d = _matrix(sp, m.ref._fock)
    aa = a.T @ m.k.T @ a
    ell = np.linalg.solve(aa, -a.T @ m.b)
    residual = m.b+m.k.T @ a @ ell
    dd = q.T @ d @ q
    u = -q @ np.linalg.solve(dd, q.T @ residual)
    z = np.linalg.solve(aa, -a.T @ m.k.T @ u)
    assert_allclose(a.T @ (m.b+m.k.T @ (a @ (ell+z)+u)), 0., atol=1e-13, rtol=0.)
    return a, ell, residual, u, z, np.linalg.eigvalsh(dd)[0]


def _roots(ref):
    result = []
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector, mode='projected')
        for spin in ('alpha', 'beta'):
            sp = _space(ref.full_space(spin, sector=sector))
            result.append(p.solve_local(sp, 2, method='dense'))
    p = ee.Problem(ref, mode='projected')
    result.append(p.solve(_truncate(p.full_space()), 2, method='dense', left=True))
    return result


@pytest.mark.parametrize('mode', ('direct', 'projected'))
def test_external_response(model, mode):
    m = model
    sp = _frames(m.full)
    a, ell, residual, u, z, gap = _direct(m, sp)
    roots = _roots(m.ref)
    output = response.solve(m.ref, *roots, space=sp, mode=mode, tile=7, batch=1, tol=1e-11)
    assert_allclose(output.bra.lam, ell, atol=3e-12, rtol=0.)
    assert_allclose(output.induced_lambda, z, atol=3e-12, rtol=0.)
    assert_allclose(output.full_residual, np.linalg.norm(residual), atol=5e-12, rtol=0.)
    assert_allclose(output.external_dual_norm, np.linalg.norm(u), atol=3e-12, rtol=0.)
    assert_allclose(output.induced_dual_norm, np.linalg.norm(z), atol=3e-12, rtol=0.)
    assert_allclose(output.minimum_gap, gap, atol=1e-12, rtol=0.)
    assert output.response_residual < 1e-11
    assert len(output.pair_gaps) == len(sp.pairs)
    assert output.strong.all()
    assert_allclose(min(output.pair_gaps), gap, atol=1e-12, rtol=0.)
    for index, p in enumerate(m.full.pairs):
        assert_allclose(output.pair_norms[index], np.linalg.norm(u[p.sl]), atol=1e-11, rtol=0.)
        assert_allclose(output.pair_residual[index], np.linalg.norm(residual[p.sl]),
                        atol=1e-11, rtol=0.)
    bare = replace(output.bra, space=m.full, lam=a @ ell+u)
    total = replace(bare, lam=a @ (ell+z)+u)
    for roots_i, change in zip(roots[:-1], output.shifts[:-1]):
        s = int(roots_i.space.spin == 'beta')
        before, after = [dy.orbitals(b, roots_i) for b in (bare, total)]
        assert_allclose(change.external_mo[s], before.ground_mo[s]-change.original.ground_mo[s],
                        atol=3e-12, rtol=0.)
        assert_allclose(change.induced_mo[s], after.ground_mo[s]-before.ground_mo[s],
                        atol=3e-12, rtol=0.)
        assert_allclose(change.residue_shift, after.residue-change.original.residue,
                        atol=3e-12, rtol=0.)
        for field in ('ground_mo', 'charged_mo', 'ground_ao', 'charged_ao'):
            for p, q in zip(getattr(change.corrected, field), getattr(after, field)):
                assert_allclose(p, q, atol=3e-12, rtol=0.)
    p = ee.Problem(m.ref, mode=mode)
    change = output.shifts[-1]
    for bra, data in zip((output.bra, bare, total), (change.original, change.external,
                                                    change.corrected)):
        control = p.absorption(roots[-1], bra=bra)
        for field in ('r0', 'mu_0k', 'mu_k0', 'f'):
            assert_allclose(getattr(data, field), getattr(control, field), atol=3e-12, rtol=0.)
        for field in ('dm_0k', 'dm_k0'):
            for x, y in zip(getattr(data, field), getattr(control, field)):
                assert_allclose(x, y, atol=3e-12, rtol=0.)
    assert_allclose(change.strength_shift, change.corrected.f-change.original.f, atol=1e-15)


def test_corrected_fields(model):
    """Evaluate the approximate Lambda wavefunction with true field operators."""
    m = model
    sp = _truncate(m.full, 1)
    a, ell, _, u, z, _ = _direct(m, sp)
    lam = a @ (ell+z)+u
    roots = _roots(m.ref)
    no = sum(sp.nocc)
    occ, vir = m.ops[:no], m.ops[no:]
    ground = _exp_action(-m.t.T, m.phi+m.basis @ lam, no)
    report = response.solve(m.ref, *roots, space=sp, mode='projected', tol=1e-11)
    for x, row in zip(roots[:-1], report.shifts):
        s = int(row.spin == 'beta')
        field = [op if row.sector == 'IP' else op.T
                 for op, t in zip(m.ops, m.spins) if t == s]
        operator = getattr(eom_uccsd, 'EOM'+row.sector)(m.cc)
        right = np.column_stack([_state(row.sector, operator, m.spins, y, m.phi, occ, vir)
                                 for y in x.space.expand(x.right)])
        left = np.column_stack([_state(row.sector, operator, m.spins, y, m.phi, occ, vir)
                                for y in x.space.expand(x.left)])
        ket = _exp_action(m.t, right, no)
        bra = _exp_action(-m.t.T, left, no)
        c = bra.T @ np.column_stack([op @ m.ket for op in field])
        g = ket.T @ np.column_stack([op @ ground for op in field])
        assert_allclose(row.corrected.charged_mo[s], c, atol=3e-12, rtol=0.)
        assert_allclose(row.corrected.ground_mo[s], g, atol=3e-12, rtol=0.)
        assert_allclose(row.corrected.residue, np.sum(c*g, axis=1), atol=3e-12, rtol=0.)
    y = roots[-1]
    right, left = (m.full.project(y.space, v) for v in (y.right, y.left))
    ket = _exp_action(m.t, m.basis @ right.T-np.outer(m.phi, right @ lam), no)
    bra = _exp_action(-m.t.T, m.basis @ left.T, no)
    assert_allclose(ground @ ket, 0., atol=1e-12)
    data = report.shifts[-1].corrected
    for s in (0, 1):
        forward = np.stack([_field(s, m, ground, v) for v in ket.T])
        reverse = np.stack([_field(s, m, v, m.ket) for v in bra.T])
        assert_allclose(data.dm_0k[s], forward, atol=3e-12, rtol=0.)
        assert_allclose(data.dm_k0[s], reverse, atol=3e-12, rtol=0.)


def test_reduced_only_and_frozen(solver, monkeypatch):
    from electrolites import local_ueom as le
    from electrolites import _local_ueom_pno, _local_ueom_ri_factors
    ref = pair.from_dlpno(solver, missing='mp2')
    p = pair.Problem(ref, 'IP', mode='projected')
    sp = ref.local_space('beta', sector='IP')
    x = p.solve_local(sp, 2, method='dense')
    expanded = p.solve(sp, 2, method='dense')
    q = ee.Problem(ref, mode='projected')
    y = q.solve(q.local_space(), 2, left=True)
    params = dict(mode='projected', tol=1e-10)
    first = response.solve(ref, expanded, y, **params)
    full = response.solve(ref, x, y, space=q.full_space(), **params)
    assert np.isinf(full.minimum_gap)
    assert full.external_dual_norm == full.induced_dual_norm == 0.
    assert_allclose(full.shifts[0].residue_shift, 0., atol=1e-14)
    assert_allclose(full.shifts[1].strength_shift, 0., atol=1e-14)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected global T2, EOM vector or bra')

    for owner, names in (
        (_local_ueom_pno, ['back_transform', '_ov_eris', '_rotate']),
        (_local_ueom_ri_factors, ['project', '_oovv', '_rotate']),
        (type(ref.cc), ['ao2mo', 'init_amps', 'solve_lambda']),
        (ee.Space, ['expand', 'compress']), (le.SpinSpace, ['expand', 'compress']),
        (le.AttachmentSpace, ['expand', 'compress']), (le.Problem, ['matrix']),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    more = response.estimate(first.bra, x, y, batch=1, **params)
    assert_allclose(first.shifts[0].residue_shift, more.shifts[0].residue_shift, atol=1e-12)
    assert_allclose(first.shifts[1].strength_shift, more.shifts[1].strength_shift, atol=1e-12)
    for row in (more.shifts[0].external_mo, more.shifts[0].induced_mo,
                more.shifts[0].corrected.ground_mo, more.shifts[0].corrected.charged_mo):
        assert_allclose(row[0], 0., atol=0.)
        assert_allclose(row[1][:, 0], 0., atol=0.)
    assert ref.cc.l2 is ref.cc.t2 is None
    scale = np.array([[-.62], [1.21]])
    y2 = replace(y, right=y.right*scale, left=y.left/scale)
    with ref.cc.mol.with_common_origin((.35, -.3, 2.)):
        second = response.estimate(first.bra, y2, **params)
    assert_allclose(first.shifts[1].corrected.f, second.shifts[0].corrected.f, atol=1e-10)
    assert_allclose(first.shifts[1].strength_shift, second.shifts[0].strength_shift, atol=1e-10)


def test_enlargement(solver):
    ref = pair.from_dlpno(solver)
    options = dict(mode='projected', tol=1e-10, coverage=.87, add=2, max_steps=3, target=1e-8,
                   weight='amplitude')
    a, b = [dy.refine_lambda(ref, warm_start=warm, **options) for warm in (False, True)]
    assert len(a.steps) == len(b.steps) == 3
    for x, y in zip(a.steps, b.steps):
        assert x.matvecs and y.matvecs
        assert x.space.size == y.space.size
        assert x.minimum_gap > .01 and x.external_norm > 0.
        assert_allclose(x.lam, x.space.project(y.space, y.lam), atol=1e-9, rtol=0.)
        assert_allclose(x.external_norm, y.external_norm, atol=1e-9, rtol=0.)
    assert np.min(np.diff([step.space.size for step in a.steps])) > 0
    assert a.steps[-1].full_residual < a.steps[0].full_residual


def test_failures(model):
    ref, sp = model.ref, _truncate(model.full)
    p = ee.Problem(ref, mode='projected')
    x = p.solve(sp, 2, method='dense', left=True)
    bra = dy.solve_lambda(ref, sp, mode='projected')
    with pytest.raises(ValueError, match='provide'):
        response.solve(ref)
    with pytest.raises(TypeError, match='Lambda'):
        response.estimate(None, x)
    with pytest.raises(ValueError, match='paired'):
        response.estimate(bra, replace(x, left=None))
    with pytest.raises(RuntimeError, match='Lambda projected residual'):
        response.estimate(replace(bra, lam=bra.lam+1.), x)
    with pytest.raises(RuntimeError, match='Lambda external gap'):
        response.estimate(bra, x, min_gap=100.)
    for gap in (True, -1., np.inf, 1j, np.nan):
        with pytest.raises(ValueError, match='min_gap'):
            FockModel(ref, gap)
    for key in ('tie_tol', 'weight'):
        with pytest.raises(ValueError, match=key):
            dy.refine_lambda(ref, target=1e-8, **{key: 'wrong'})
    y = p.solve(sp, 3, method='dense', left=True)
    degenerate = replace(y, energies=np.array([.7, .45, .70000001]))
    z = response.estimate(bra, degenerate)
    assert 'roots 1 and 3 are nearly degenerate' in z.warnings[0]
