"""Spin-resolved 0→k and k→0 densities with independent field operators."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc
from pyscf.cc import uccsd

from benchmarks.local_uee_pair_density import DATA, _canonical
from electrolites import local_uee_pair as ee, local_ueom_pair_dyson as dy
from test_local_steom_pair import _exact
from test_local_uee_pair import _reference, _truncate, h5, model
from test_local_ueom_pair import refs, solver, source
from test_steom import fock_space
from test_ueom_dyson import _exp_action

__all__ = ['h5', 'model', 'refs', 'solver', 'source', 'fock_space']


def _field(spin, m, left, right):
    ops = [op for s, op in zip(m.spins, m.ops) if s == spin]
    return np.stack([op @ right for op in ops]) @ np.stack([op @ left for op in ops]).T


@pytest.mark.parametrize('domains', ['local', 'full', 'mixed'])
def test_explicit_fields(model, domains):
    m = model
    p = ee.Problem(m.ref, mode='projected')
    sp = m.full if domains == 'full' else _truncate(m.full)
    other = m.full if domains == 'mixed' else sp
    bra = dy.solve_lambda(m.ref, other, mode='projected', tol=1e-11)
    roots = p.solve(sp, 2, properties=bra, method='dense')
    result = roots.absorption
    assert result.bra is bra
    n = sum(sp.nocc)
    q = m.full.project(other, np.eye(other.size))
    lam = np.linalg.solve(q @ m.k.T @ q.T, -q @ m.b) @ q
    ground = _exp_action(-m.t.T, m.phi+m.basis @ lam, n)
    right, left = (m.full.project(sp, v) for v in (roots.right, roots.left))
    c = -right @ lam
    bra_k = _exp_action(-m.t.T, m.basis @ left.T, n)
    ket_k = _exp_action(m.t, m.basis @ right.T+np.outer(m.phi, c), n)
    assert_allclose(result.r0, c, atol=5e-12, rtol=0)
    assert_allclose(ground @ ket_k, np.zeros(2), atol=1e-13)
    assert_allclose(bra_k.T @ m.ket, np.zeros(2), atol=1e-13)
    assert_allclose(bra_k.T @ ket_k, np.eye(2), atol=1e-12)
    moments = np.zeros((2, 2, 3))
    dip = -m.cc.mol.intor_symmetric('int1e_r', comp=3)
    for s, mo in enumerate(m.cc.mo_coeff):
        a = np.stack([_field(s, m, ground, x) for x in ket_k.T])
        b = np.stack([_field(s, m, y, m.ket) for y in bra_k.T])
        for j, (data, target) in enumerate(((result.dm_0k[s], a), (result.dm_k0[s], b))):
            assert_allclose(data, target, atol=5e-12, rtol=0)
            assert_allclose(np.trace(data, axis1=1, axis2=2), 0., atol=3e-14)
            moments[j] += np.einsum('xpq,kqp->kx', mo.T @ dip @ mo, target)
    assert_allclose(result.mu_0k, moments[0], atol=5e-12, rtol=0)
    assert_allclose(result.mu_k0, moments[1], atol=5e-12, rtol=0)
    assert_allclose(result.f, (2./3.)*roots.energies*np.sum(moments[0]*moments[1], axis=1),
                    atol=5e-12, rtol=0)
    assert result.left_residual.max() < 1e-11



def test_independent_uccsd_and_gauge(refs):
    bt, ref = refs
    p = ee.Problem(ref, mode='projected')
    sp = p.local_space()
    roots = p.solve(sp, 2, left=True, tol=1e-9)
    a = p.absorption(roots, tol=1e-10)
    assert a.bra.space is sp
    fwd, rev = _canonical(bt.cc, roots, a.bra)
    assert_allclose(a.dm_0k, fwd, atol=2e-12, rtol=0)
    assert_allclose(a.dm_k0, rev, atol=2e-12, rtol=0)
    scale = np.array([-.21, 3.2])[:, None]
    other = replace(roots, left=roots.left/scale, right=roots.right*scale)
    with ref.cc.mol.with_common_origin((1.1, -2.9, 4.7)):
        b = p.absorption(other, bra=a.bra)
    assert_allclose(b.mu_0k, a.mu_0k*scale, atol=2e-12, rtol=0)
    assert_allclose(b.mu_k0, a.mu_k0/scale, atol=2e-12, rtol=0)
    assert_allclose(b.f, a.f, atol=2e-12, rtol=0)


def test_reduced_density_and_guards(model, monkeypatch):
    def forbidden(*args, **kw):
        raise AssertionError('unexpected global amplitude or trial construction')

    ref = model.ref
    p = ee.Problem(ref, mode='projected')
    sp = _truncate(model.full)
    for owner, names in ((ee.Space, ['expand', 'compress']),
                         (type(ref.cc), ['ao2mo', 'init_amps', 'solve_lambda'])):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    roots = p.solve(sp, 2, properties='fixed_t', check_full=True)
    props = roots.absorption
    assert props.lambda_residual <= 1e-9
    assert props.singles_residual >= 0.
    assert props.bra.full_residual > 1e-5
    assert props.bra.cache_bytes == p.cache_bytes
    expected = dy.solve_lambda(ref, sp, mode='projected')
    assert_allclose(props.lam, expected.lam, atol=1e-12)
    assert_allclose(props.bra.full_residual, expected.full_residual, atol=1e-12)
    with pytest.raises(ValueError, match='Lambda'):
        p.solve(sp, properties=True)
    with pytest.raises(ValueError, match='Lambda'):
        p.absorption(roots, bra=replace(props.bra, reference=replace(ref)))
    with pytest.raises(ValueError, match='paired'):
        p.absorption(replace(roots, left=None))


def test_closed_shell_limit(fock_space):
    """Singlet strengths and exactly dark triplets from one M_s=0 problem."""
    from electrolites import local_ee_pair as restricted
    c = fock_space[0]
    r = _exact(c)
    u = cc.UCCSD(c._scf.to_uhf())
    u.t1, u.t2 = uccsd.amplitudes_from_rccsd(c.t1, c.t2)
    ref = _reference(u, 1.)
    p = ee.Problem(ref, mode='projected')
    roots = p.solve(p.full_space(), 6, method='dense', properties='fixed_t', tol=1e-10)
    props = roots.absorption
    counts = []
    for triplet in (False, True):
        op = restricted.Problem(r, triplet=triplet)
        x = op.solve(op.full_space(), 6, method='dense', tol=1e-10,
                     properties=False if triplet else 'fixed_t')
        keep = []
        for i, e in enumerate(roots.energies):
            k = np.argmin(abs(x.energies-e))
            if abs(x.energies[k]-e) > 1e-9:
                continue
            keep.append(i)
            for a, b in (props.dm_0k, props.dm_k0):
                assert_allclose(a[i], (-1 if triplet else 1)*b[i], atol=2e-9, rtol=0)
            if triplet:
                assert abs(props.f[i]) < 1e-18
            else:
                assert_allclose(props.f[i], x.absorption.f[k], atol=1e-9, rtol=0)
        counts.append(len(keep))
    assert min(counts) > 0 and sum(counts) == len(roots.energies)


def test_archive():
    ee_data = json.loads(DATA.with_name('local_uee_pair.json').read_text())['rows']
    data = json.loads(DATA.read_text())
    assert set(data) == set(ee_data)
    for name, records in data.items():
        for label, row in records.items():
            sp, bra = label.split('_')
            e = ee_data[name]['neutral']
            target = e['steps'][0]['energy'] if sp == 'local' else e['limit']
            assert_allclose(row['energy'], target, atol=1e-8, rtol=0)
            a, b = map(np.array, (row['mu_0k'], row['mu_k0']))
            f = (2./3.)*np.array(row['energy'])*np.sum(a*b, axis=1)
            assert_allclose(row['f'], f, atol=1e-11, rtol=0)
            assert row['trace'] < 1e-12 and row['same_bra_error'] < 1e-8
            if bra == 'full':
                assert row['dense_bra_error'] < 1e-8
            else:
                assert row['dense_bra_error'] > 1e-4
        if name != 'limit':
            for sp in ('full', 'local'):
                a, b = (records[sp+'_'+k] for k in ('full', 'local'))
                assert_allclose(a['mu_k0'], b['mu_k0'], atol=1e-13, rtol=0)
