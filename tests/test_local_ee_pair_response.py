"""RHF singlet response via independent determinant and UCCSD fields."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc
from pyscf.cc import uccsd
from scipy.linalg import expm, null_space

from electrolites import local_eom as le, local_ee_pair as ee, local_eom_pair as pair
from electrolites import local_eom_pair_dyson as dy, local_eom_pair_response as response
from electrolites import local_uee_pair as uee, local_ueom_pair as upair
from electrolites import local_ueom_pair_response as uresponse
from test_local_ee_pair import _model
from test_local_ee_pair_density import _local
from test_local_eom import _rotation
from test_local_eom_pair import refs, solver, water
from test_local_eom_pair_response import _fock
from test_local_uee_pair import _reference
from test_steom import fock_space

__all__ = ['fock_space', 'refs', 'solver', 'water']


@pytest.fixture(scope='module', params=[1., .8])
def rhf(fock_space, request):
    c, a, hbar, phi = fock_space
    ref, h, t, op, operator = _model(c, request.param, a, hbar)
    full = ee.Space(ref.full_space('IP'))
    b = np.column_stack([operator(x) @ phi for x in full.expand(np.eye(full.size))])
    g = b.T @ b
    k = np.linalg.solve(g, b.T @ (h @ b-(phi @ h @ phi)*b))
    dip = -c.mo_coeff.T @ c.mol.intor_symmetric('int1e_r', comp=3) @ c.mo_coeff
    return SimpleNamespace(c=c, ref=ref, scale=request.param, full=full, basis=b, g=g,
                           h=h, k=k, source=phi @ h @ b, phi=phi, e=expm(t), inv=expm(-t),
                           dip=dip, op=np.asarray(op), field=a)


def _projection(m, missing=False):
    q = _rotation(.37)[:, :1]
    r = q[:, :0] if missing else q
    sp = ee.Space(le.LocalSpace('IP', np.eye(2), (q, r, -r, np.eye(2))))
    p = m.full.project(sp, np.eye(sp.size)).T
    x = np.linalg.solve(p.T @ m.k.T @ p, -p.T @ m.source)
    b = null_space(p.T)
    d = _fock(m.c, m.ref._fock, sp, m.full)
    residual = m.source+m.k.T @ p @ x
    u = -b @ np.linalg.solve(b.T @ d @ b, b.T @ residual)
    z = np.linalg.solve(p.T @ m.k.T @ p, -p.T @ m.k.T @ u)
    return sp, p, x, residual, u, z


def _states(m):
    charged = [pair.Problem(m.ref, s, mode='projected').solve_local(m.ref.full_space(s), 2)
               for s in ('IP', 'EA')]
    p = ee.Problem(m.ref, mode='projected')
    return [*charged, p.solve(_local(2, 2), 3, left=True, method='dense')]


def _spin_reference(m):
    """Use identical occupied rotations and exact RI factors for both spins."""
    u = cc.UCCSD(m.c._scf.to_uhf())
    u.t1, u.t2 = uccsd.amplitudes_from_rccsd(m.scale*m.c.t1, m.scale*m.c.t2)
    model = _reference(u, 1.)
    amps = {(s, t, i, j): u.t2[s+t][i, j] for s, t, i, j in model.amplitudes}
    return replace(model, occupied=(m.ref.occupied,)*2, amplitudes=amps, singles=u.t1,
                   e_reference=m.ref.e_reference)


def _spin_space(sp):
    n, v = sp.nocc, sp.nvir
    model = {}
    for p in sp.pairs:
        model[0, 1, p.i, p.j] = model[0, 1, p.j, p.i] = (p.q, p.q)
        if p.i != p.j:
            for s in (0, 1):
                model[s, s, p.i, p.j] = (p.q,)
    return uee.Space((np.eye(n),)*2, (v,)*2, model)


def _spin_row(m, sp, row, other):
    a, b = m.c.vector_to_amplitudes(sp.expand(row))
    return other.compress(uccsd.amplitudes_to_vector(*uccsd.amplitudes_from_rccsd(a, b)))


def _spin_states(m, roots, uref):
    rows = [upair.Problem(uref, s, mode='projected').solve_local(
        uref.full_space('alpha', sector=s), 2, method='dense') for s in ('IP', 'EA')]
    x = roots[-1]
    sp = _spin_space(x.space)
    up = uee.Problem(uref, mode='projected')
    # Lift the RHF singlets and their physical duals into the joint spin
    # space, then check both unrestricted eigen-equations explicitly.
    right, left = [np.stack([_spin_row(m, x.space, r, sp) for r in a])
                   for a in (x.right, x.space.metric(x.left, inverse=True))]
    for a, side in ((right, False), (left, True)):
        assert_allclose(up.action(sp, a, left=side), x.energies[:, None]*a,
                        atol=1e-11, rtol=0.)
    assert_allclose(left @ right.T, np.eye(len(right)), atol=1e-11, rtol=0.)
    rows.append(uee.Roots(sp, x.e_reference, x.energies, right, left,
                          x.singles_weight, x.projected_residual, uref))
    return rows


def _fields(m, roots, x):
    left = (m.phi+m.basis @ np.linalg.solve(m.g, x)) @ m.inv
    sub = m.full.project(roots.space, np.eye(roots.space.size)).T
    b = m.basis @ sub
    r0 = -roots.right @ sub.T @ x
    rk = m.e @ (b @ roots.right.T+np.outer(m.phi, r0))
    lk = np.linalg.solve(b.T @ b, roots.left.T).T @ b.T @ m.inv
    assert_allclose(left @ rk, 0., atol=2e-13)
    fwd = np.zeros((len(r0), *m.op.shape[:2]))
    rev = np.zeros_like(fwd)
    for i, j in np.ndindex(*m.op.shape[:2]):
        fwd[:, i, j] = left @ m.op[j, i] @ rk
        rev[:, i, j] = lk @ m.op[j, i] @ m.e @ m.phi
    a, b = np.einsum('xpq,skqp->skx', m.dip, [fwd, rev])
    return response.Transition(r0, fwd, rev, a, b, (2./3.)*roots.energies*np.sum(a*b, axis=1))


@pytest.mark.parametrize('missing', [False, True])
def test_fields(rhf, missing):
    m = rhf
    sp, p, x, residual, u, z = _projection(m, missing)
    roots = _states(m)
    original, external, corrected = [_fields(m, roots[-1], row) for row in
                                     (p @ x, p @ x+u, p @ (x+z)+u)]
    for mode in ('direct', 'projected'):
        out = response.solve(m.ref, *roots, space=sp, mode=mode, tol=1e-12, batch=1)
        assert_allclose(sp.metric(out.bra.lam), x, atol=1e-11, rtol=0.)
        assert_allclose(sp.metric(out.induced_lambda), z, atol=1e-11, rtol=0.)
        assert_allclose(out.full_residual, np.linalg.norm(residual), atol=1e-11, rtol=0.)
        assert out.response_residual < 1e-12
        assert [s.sector for s in out.shifts] == ['IP', 'EA', 'EE']
        change = out.shifts[-1]
        for val, expected in [(change.original, original), (change.external, external),
                              (change.corrected, corrected)]:
            for key in ('r0', 'dm_0k', 'dm_k0', 'mu_0k', 'mu_k0', 'f'):
                assert_allclose(getattr(val, key), getattr(expected, key), atol=2e-11, rtol=0.)
            assert_allclose(np.trace(val.dm_0k, axis1=1, axis2=2), 0., atol=1e-13)
        assert_allclose(change.strength_shift, corrected.f-original.f, atol=1e-11, rtol=0.)


def test_no_lift_origin_and_full_limit(refs, monkeypatch):
    _, ref = refs
    p = ee.Problem(ref, mode='projected')
    x = p.solve(p.local_space(), 2, left=True)
    bra = dy.solve_lambda(ref, mode='projected')
    opts = dict(mode='projected')
    a = response.estimate(bra, x, **opts)
    full = response.solve(ref, x, space=p.full_space(), **opts)
    assert full.external_dual_norm == full.induced_dual_norm == 0.
    assert_allclose(full.shifts[0].strength_shift, 0., atol=1e-14)
    with pytest.raises(ValueError, match='paired'):
        response.estimate(bra, replace(x, left=None))
    scale = np.array([[-.63], [1.82]])
    y = replace(x, right=scale*x.right, left=x.left/scale)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected expansion')

    for obj, names in ((ee.Space, ['expand', 'compress']),
                       (type(ref.cc), ['ao2mo', 'solve_lambda', 'init_amps'])):
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)
    with ref.cc.mol.with_common_origin((1.2, -.14, 3.)):
        b = response.estimate(bra, y, batch=1, **opts)
    assert_allclose(a.shifts[0].strength_shift, b.shifts[0].strength_shift, atol=1e-10, rtol=0.)
    assert ref.cc.t2 is ref.cc.l2 is None


def test_closed_shell_unrestricted_limit(rhf):
    m = rhf
    uref = _spin_reference(m)
    sp = _projection(m)[0]
    usp = _spin_space(sp)
    roots = _states(m)
    spin = _spin_states(m, roots, uref)
    for a, b in zip(roots, spin):
        assert_allclose(a.energies, b.energies, atol=1e-10, rtol=0.)
    cfg = dict(mode='projected', tol=1e-12)
    r = response.solve(m.ref, *roots, space=sp, **cfg)
    u = uresponse.solve(uref, *spin, space=usp, **cfg)
    for a, b in ((r.bra.lam, u.bra.lam), (r.induced_lambda, u.induced_lambda)):
        assert_allclose(_spin_row(m, sp, a, usp), b, atol=1e-11, rtol=0.)
    for a, b in zip(r.shifts[:2], u.shifts[:2]):
        assert_allclose(a.original.residue, b.original.residue, atol=1e-10, rtol=0.)
        assert_allclose(a.residue_shift, b.residue_shift, atol=1e-10, rtol=0.)
    for name in ('original', 'external', 'corrected'):
        a, b = [getattr(obj.shifts[-1], name) for obj in (r, u)]
        for key in ('dm_0k', 'dm_k0'):
            assert_allclose(getattr(a, key), sum(getattr(b, key)), atol=1e-11, rtol=0.)
        assert_allclose(a.f, b.f, atol=1e-11, rtol=0.)
