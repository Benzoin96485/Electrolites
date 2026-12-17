"""CPU checks of spin-resolved state tracking in a changing AO basis."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import gto

from electrolites.eom_tracking import EETracker


def example(x=0.):
    mol = gto.M(atom=f'H 0 0 0; H 0 0 1; H {x} 1 0', spin=1, basis='sto-3g', verbose=0)
    s = mol.intor_symmetric('int1e_ovlp')
    c = np.linalg.inv(np.linalg.cholesky(s)).T
    masks = (np.array([True]*3), np.array([True, False, True]))
    cc = SimpleNamespace(mol=mol, mo_coeff=(c.copy(), c.copy()), get_frozen_mask=lambda: masks)
    rng = np.random.default_rng(304)
    props = dict(e=np.array([.12, .24, .25]))
    for key in ('dm_0k', 'dm_k0'):
        props[key] = tuple(rng.normal(size=(3, n, n)) for n in (3, 2))
    return cc, props


def test_orbital_and_state_changes():
    old, ref = example()
    tracker = EETracker(1)
    first = tracker.update(old, ref)
    assert first.accepted and first.index == 1 and first.scores is None
    new, p = example()
    for i, (c, mask) in enumerate(zip(new.mo_coeff, new.get_frozen_mask())):
        u = np.linalg.qr(np.random.default_rng(i).normal(size=(mask.sum(),)*2))[0]
        c[:, mask] = c[:, mask] @ u
        for key, factor in (('dm_0k', -5.), ('dm_k0', -.2)):
            d = p[key][i]
            d[:] = factor * (u.T @ d[[1, 2, 0]] @ u)
            ref[key][i].fill(0.)  # the saved reference must survive mutation
        old.mo_coeff[i].fill(0.)
    result = tracker.update(new, p)
    assert result.accepted and result.index == 0
    assert_allclose(result.scores[0], 1., atol=2e-14, rtol=0)


def test_cross_geometry():
    old, ref = example()
    new, p = example(.38)
    tracker = EETracker(1)
    tracker.update(old, ref)
    result = tracker.update(new, p)
    # Independent contraction of the two AO operators with four AO indices.
    cross = gto.intor_cross('int1e_ovlp', old.mol, new.mol)

    def ao(cc, pair):
        return np.array([c[:, mask] @ d @ c[:, mask].T for c, mask, d in
                         zip(cc.mo_coeff, cc.get_frozen_mask(), pair)])

    def norms(d, cc):
        s = cc.mol.intor_symmetric('int1e_ovlp')
        return np.sqrt(np.einsum('skij,skab,ia,jb->k', d, d, s, s))

    prod = 1.
    for k in ('dm_0k', 'dm_k0'):
        a, b = ao(old, ref[k]), ao(new, p[k])
        prod *= np.einsum('sij,skab,ia,jb->k', a[:, 1], b, cross, cross) / (
            norms(a, old)[1]*norms(b, new))
    assert_allclose(result.scores, np.sqrt(np.maximum(prod, 0)), atol=1e-13)
    assert result.accepted and result.index == 1


def test_deferred_reference():
    # A state may be identified before the gradient fails to converge.
    # A retry must still see the previous geometry, even after a root swap.
    tracker = EETracker(1)
    tracker.update(*example())
    cc, p = example(.38)
    for k in ('dm_0k', 'dm_k0'):
        for d in p[k]:
            d[:] = d[[1, 2, 0]]
    candidate, reference = tracker._propose(cc, p)
    assert candidate.accepted and candidate.index == 0
    retry, _ = tracker._propose(*example())
    assert retry.index == 1
    assert_allclose(retry.scores[1], 1., atol=1e-13, rtol=0)
    tracker._commit(candidate, reference)
    at_new = tracker.update(cc, p)
    assert at_new.accepted and at_new.index == 0
    assert_allclose(at_new.scores[0], 1., atol=1e-13, rtol=0)


def test_rejections_keep_reference():
    tracker = EETracker(1)
    tracker.update(*example())
    for reason in ('both_zero', 'one_zero', 'opposite', 'tie', 'degenerate'):
        cc, p = example()
        if reason == 'degenerate':
            p['e'][2] = p['e'][1]
        for k in ('dm_0k', 'dm_k0'):
            for d in p[k]:
                if reason == 'tie':
                    d[0] = d[1]
                elif reason == 'both_zero' or (k == 'dm_k0' and reason == 'one_zero'):
                    d.fill(0)
                elif reason == 'opposite':
                    d[:] = d[1] if k == 'dm_0k' else -d[1]
        selection = tracker.update(cc, p)
        assert not selection.accepted and selection.index == 1
    result = tracker.update(*example())
    assert result.accepted and result.index == 1
    assert_allclose(result.scores[1], 1.)


def test_invalid():
    cc, p = example()
    assert_raises(ValueError, EETracker, -1)
    assert_raises(ValueError, EETracker, threshold=np.nan)
    assert_raises(ValueError, EETracker(3).update, cc, p)
    assert_raises(ValueError, EETracker().update, cc, {})
    assert_raises(RuntimeError, EETracker().update, cc, dict(p, converged=[True, False, True]))
    assert_raises(ValueError, EETracker().update, cc, dict(p, e=p['e'].astype(complex)))
    assert_raises(ValueError, EETracker().update, cc, dict(p, e=np.ones(3)))
    assert_raises(ValueError, EETracker().update, cc, dict(p, dm_0k=p['dm_0k'][::-1]))
    for d in p['dm_k0']:
        d.fill(0)
    assert_raises(ValueError, EETracker().update, cc, p)
