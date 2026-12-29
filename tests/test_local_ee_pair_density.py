"""Stationary-adjoint and physical-bra RHF singlet transition densities."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc
from pyscf.cc import uccsd
from scipy.linalg import expm

from benchmarks.local_ee_pair_density import CASES, DATA
from electrolites import bt_eom, local_eom as le, local_ee_pair as ee
from electrolites import local_eom_pair_dyson as dy, local_uee_pair as uee
from test_local_ee_pair import _model
from test_local_uee_pair import _reference
from test_local_eom_pair import refs, solver, water
from test_steom import fock_space

__all__ = ['fock_space', 'refs', 'solver', 'water']


def _local(o, v):
    allowed = [[0], [0, 1], [0, 1], [1]]
    return ee.Space(le.LocalSpace('IP', np.eye(o), tuple(np.eye(v)[:, p] for p in allowed)))


@pytest.mark.parametrize('scale', [1., .8])
@pytest.mark.parametrize('domains', ['full', 'local', 'local_full', 'full_local'])
def test_explicit_physical_bra(fock_space, scale, domains):
    """Solve both bra equations in the H4 Fock space and apply each field."""
    c, a, hbar, phi = fock_space
    o, v = c.t1.shape
    ref, h, t, op, operator = _model(c, scale, a, hbar)
    p = ee.Problem(ref, mode='projected', batch_mb=10.)
    local, full = _local(o, v), p.full_space()
    sp = local if domains.startswith('local') else full
    other = local if domains.endswith('local') else full

    def ops(space):
        return np.stack([operator(x) for x in space.expand(np.eye(space.size))])

    b = (ops(sp) @ phi).T
    g = (ops(other) @ phi).T
    energy = phi @ h @ phi
    k = g.T @ (h @ g-energy*g)
    j = b.T @ (h @ b-(ops(sp) @ (h @ phi)).T)
    physical = np.linalg.solve(k.T, -phi @ h @ g)
    connected = np.linalg.solve(j.T, -phi @ h @ b)
    old = p.solve(sp, 3, method='dense', tol=1e-10, properties='fixed_t')
    assert_allclose(old.absorption.lam, connected, atol=1e-10, rtol=0.)
    opt = 'fixed_t_bra' if sp is other else dy.solve_lambda(ref, other, tol=1e-11)
    roots = p.solve(sp, 3, method='dense', tol=1e-10, properties=opt, check_full=True)
    res = roots.absorption
    assert res.bra.space is other and res.lam is res.bra.lam
    if sp is not other:
        assert res.bra is opt
    assert_allclose(res.lam, physical, atol=1e-10, rtol=0.)
    assert res.lambda_residual < 1e-10
    assert res.bra.full_residual is not None
    assert_allclose(roots.energies, old.energies, atol=1e-12, rtol=0.)
    assert_allclose(res.dm_k0, old.absorption.dm_k0, atol=1e-12, rtol=0.)
    if sp is other:
        if scale == 1.:
            assert_allclose(physical, connected, atol=1e-9, rtol=0.)
        else:
            assert np.linalg.norm(physical-connected) > 1e-5
            assert np.linalg.norm(res.dm_0k-old.absorption.dm_0k) > 1e-5

    # Direct determinant matrix elements in both directions. The Lambda
    # coefficients remain in g even when the excited roots are in b.
    left = np.linalg.solve(b.T @ b, roots.left.T).T
    r0 = -(phi+g @ physical) @ b @ roots.right.T
    assert_allclose(res.r0, r0, atol=1e-10, rtol=0.)
    u, w = expm(t), expm(-t)
    l0, lk = (phi+g @ physical) @ w, left @ b.T @ w
    r0, rk = u @ phi, u @ (phi[:, None]*r0+b @ roots.right.T)
    assert_allclose(l0 @ rk, np.zeros(3), atol=1e-12, rtol=0.)
    assert_allclose(lk @ rk, np.eye(3), atol=1e-12, rtol=0.)
    fwd, rev = np.zeros((2, 3, o+v, o+v))
    for i, j in np.ndindex(o+v, o+v):
        fwd[:, i, j] = l0 @ op[j][i] @ rk
        rev[:, i, j] = lk @ op[j][i] @ r0
    assert_allclose(res.dm_0k, fwd, atol=1e-10, rtol=0.)
    assert_allclose(res.dm_k0, rev, atol=1e-10, rtol=0.)
    dip = -c.mo_coeff.T @ c.mol.intor_symmetric('int1e_r', comp=3) @ c.mo_coeff
    moment = np.einsum('xpq,skqp->skx', dip, np.stack([fwd, rev]))
    assert_allclose(res.mu_0k, moment[0], atol=1e-10, rtol=0.)
    assert_allclose(res.mu_k0, moment[1], atol=1e-10, rtol=0.)
    assert_allclose(res.f, (2./3.)*roots.energies*np.sum(moment[0]*moment[1], axis=1),
                    atol=1e-10, rtol=0.)


def test_independent_density_and_gauge(refs):
    dense, ref = refs
    p = ee.Problem(ref, mode='projected')
    sp = p.local_space()
    roots = p.solve(sp, 2, left=True, tol=1e-9)
    bra = dy.solve_lambda(ref, p.full_space(), mode='projected')
    a = p.absorption(roots, bra=bra)
    b = bt_eom._moments(dense.cc, roots.energies, sp.expand(roots.right),
                        sp.expand(a.left), bra.space.expand(bra.lam))
    for x, y in zip((a.r0, a.dm_0k, a.dm_k0, a.mu_0k, a.mu_k0, a.f), b):
        assert_allclose(x, y, atol=1e-11, rtol=0.)
    scale = np.array([-.34, 2.8])[:, None]
    other = replace(roots, left=roots.left/scale, right=roots.right*scale)
    with ref.cc.mol.with_common_origin([.5, 3., -2.]):
        z = p.absorption(other, bra=bra)
    assert_allclose(z.mu_0k, a.mu_0k*scale, atol=1e-11, rtol=0.)
    assert_allclose(z.mu_k0, a.mu_k0/scale, atol=1e-11, rtol=0.)
    assert_allclose(z.f, a.f, atol=1e-11, rtol=0.)


def test_nonstationary_closed_shell_spins(fock_space):
    """The unrestricted fixed-T bra includes the same disconnected term."""
    c, a, hbar, _ = fock_space
    ref, *_ = _model(c, .8, a, hbar)
    u = cc.UCCSD(c._scf.to_uhf())
    u.t1, u.t2 = uccsd.amplitudes_from_rccsd(.8*c.t1, .8*c.t2)
    up = uee.Problem(_reference(u, 1.), mode='projected')
    y = up.solve(up.full_space(), 6, method='dense', properties='fixed_t', tol=1e-10)
    p = ee.Problem(ref, mode='projected')
    x = p.solve(p.full_space(), 6, method='dense', properties='fixed_t_bra', tol=1e-10)
    count = 0
    for i, energy in enumerate(y.energies):
        k = np.argmin(abs(x.energies-energy))
        if abs(x.energies[k]-energy) < 1e-9:
            count += 1
            assert_allclose(x.absorption.f[k], y.absorption.f[i], atol=1e-9, rtol=0.)
        else:
            assert abs(y.absorption.f[i]) < 1e-18
    assert 0 < count < 6


def test_guards_and_no_lift(refs, monkeypatch):
    _, ref = refs
    p = ee.Problem(ref, mode='projected')
    sp = p.local_space()

    def forbidden(*args, **kw):
        raise AssertionError('unexpected global excitation or ground amplitude')

    for owner, names in [(ee.Space, ['expand', 'compress']),
                         (type(ref.cc), ['init_amps', 'ao2mo', 'solve_lambda'])]:
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    roots = p.solve(sp, 2, properties='fixed_t_bra', check_full=True)
    result = roots.absorption
    expected = dy.solve_lambda(ref, sp, mode='projected')
    assert result.bra.cache_bytes == p.cache_bytes > 0
    assert_allclose(result.lam, expected.lam, atol=1e-11, rtol=0.)
    assert_allclose(result.bra.full_residual, expected.full_residual, atol=1e-11, rtol=0.)
    assert ref.cc.t2 is None
    other = replace(expected, reference=replace(ref))
    with pytest.raises(ValueError, match='Lambda'):
        p.absorption(roots, bra=other)
    with pytest.raises(ValueError, match='Lambda'):
        p.solve(sp, properties=other)
    with pytest.raises(ValueError, match='paired'):
        p.absorption(replace(roots, left=None))
    with pytest.raises(NotImplementedError, match='singlets'):
        ee.Problem(ref, triplet=True).absorption(roots)


def test_equations_and_reference_data():
    archive = json.loads(DATA.read_text())
    assert archive['frozen'] == 1 and archive['aux'] == 'def2-svp-ri'
    assert set(archive['rows']) == set(CASES)
    for name, case in archive['rows'].items():
        for key, row in case['roots'].items():
            assert row['projected'] < 1e-9
            assert row['connected_residuals'][0] < 1e-9
            assert row['physical_residuals'][1] < 1e-9
            full, same = row['physical_full'], row['physical_'+key]
            assert same['bra'] == row['dim'] == row['connected']['bra']
            assert max(full[k] for k in ('full', 'lam_error', 'density_error', 'f_error')) < 1e-8
            for field in ('connected', 'physical_full', 'physical_local'):
                if field not in row:
                    continue
                prop = row[field]
                assert prop['control'] < 1e-10 and prop['trace'] < 1e-11
                assert_allclose(sum(prop['f']), prop['total'], atol=1e-11, rtol=0.)
                if field != 'connected':
                    assert prop['delta_reverse'] == 0.
            if name == 'limit':
                assert case['norm'] < 1e-7 and same['delta_lambda'] < 1e-8
                assert same['delta_f'] < 1e-10
            else:
                assert case['norm'] > 1e-4 and same['delta_lambda'] > 1e-5
                assert min(row['physical_residuals'][0], row['connected_residuals'][1]) > 1e-5
                assert row['physical_local']['full'] > .01
                assert row['physical_local']['density_error'] > 1e-3
            if name == 'hf':
                assert np.ptp(row['energies']) < 1e-8
