"""Host checks of polarized, ordered spin-flip transition tracking."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import gto

from benchmarks.ueom_sf_tracking import ao_scores, heh, snapshot
from electrolites._ueom_sf_left import SpinFlipPairs
from electrolites.ueom_sf_density import SpinFlipDensities
from electrolites.ueom_sf_tracking import SFTracker


def example(x=0., signs=(-1, -1, -1), *, basis='sto-3g', groups=None, energies=None):
    """Synthetic one-body inputs. The paired metadata fixes order and spin."""
    mol = gto.M(atom=f'H 0 0 0; H 0 0 1; H {x} 1 0', spin=1, basis=basis, verbose=0)
    n = mol.nao_nr()
    s = mol.intor_symmetric('int1e_ovlp')
    c = np.linalg.inv(np.linalg.cholesky(s)).T
    masks = (np.ones(n, dtype=bool), np.arange(n) != 1)
    coeff = (c.copy(), c.copy())
    cc = SimpleNamespace(mol=mol, mo_coeff=coeff, get_frozen_mask=lambda: masks,
                         reference='UHF', converged=True)
    active = tuple(m[:, mask] for m, mask in zip(coeff, masks))
    rng = np.random.default_rng(773)
    e = np.array([.1, .2, .3] if energies is None else energies)
    m = len(e)
    pairs = SpinFlipPairs(e, np.array(signs), np.eye(m), np.eye(m), e.copy(),
                          np.zeros(m), np.zeros(m), groups or tuple((i,) for i in range(m)), m)
    d, r = [], []
    for delta in signs:
        shape = (n-1, n) if delta == -1 else (n, n-1)
        d.append(rng.standard_normal(shape))
        r.append(rng.standard_normal(shape[::-1]))
    return cc, SpinFlipDensities(pairs, (), tuple(d), tuple(r), (), active, (), s, None)


def test_heh_all_polarized_roots_against_fci():
    errors = heh()
    assert max(errors.values()) < 2.e-8, errors
    assert errors['forbidden'] == 0.


@pytest.mark.parametrize('delta', [-1, 1])
@pytest.mark.parametrize('scale', [-5., 1.e220, -1.e-220])
def test_rotation_reordering_scale_and_saved_copy(delta, scale):
    old, ref = example(signs=(delta,)*3)
    tracker = SFTracker(index=np.int64(1))
    first = tracker.update(old, ref)
    assert first.accepted and first.index == 1 and first.scores is None
    # All old inputs may be overwritten between scan steps.
    old.mol.set_geom_('H 0 0 0; H 0 0 2; H .6 1 0')
    for block in (*old.mo_coeff, *ref.active, *ref.dm_0k, *ref.dm_k0):
        block.fill(0.)
    cc, d = example(signs=(delta,)*3)
    rotations = []
    rng = np.random.default_rng(604)
    for c, mask, active in zip(cc.mo_coeff, cc.get_frozen_mask(), d.active):
        u, _ = np.linalg.qr(rng.standard_normal((mask.sum(),)*2))
        rotations.append(u)
        c[:, mask] = active @ u
        active[:] = c[:, mask]
    hole, particle = rotations if delta == -1 else rotations[::-1]
    order = (1, 2, 0)
    rotated = replace(d,
                      dm_0k=tuple(scale * (particle.T @ d.dm_0k[i] @ hole) for i in order),
                      dm_k0=tuple((hole.T @ d.dm_k0[i] @ particle)/scale for i in order))
    selection = tracker.update(cc, rotated)
    assert selection.accepted and selection.index == 0
    assert_allclose(selection.scores[0], 1., atol=1.e-13, rtol=0.)
    retry = tracker.update(*example(signs=(delta,)*3))
    assert retry.accepted and retry.index == 1
    assert_allclose(retry.scores[1], 1., atol=1.e-13, rtol=0.)


@pytest.mark.parametrize('basis', ['sto-3g', '6-31g'])
def test_two_ao_indices_and_both_ordered_transitions(basis):
    old, a = example(signs=(1, -1, -1))
    new, b = example(.37, signs=(1, -1, -1), basis=basis)
    tracker = SFTracker(1, threshold=.99)
    tracker.update(old, a)
    result = tracker.update(new, b)
    reference = ao_scores(snapshot(old, a), snapshot(new, b), 1)
    assert_allclose(result.scores, reference, rtol=0., atol=1.e-13)
    assert result.scores[0] == 0.
    assert not result.accepted
    assert_allclose(tracker.update(old, a).scores[1], 1., rtol=0., atol=1.e-13)


def test_cross_sector_degeneracy_and_competition():
    cc, d = example(signs=(1, -1, -1), energies=(.1, .1, .3), groups=((0, 1), (2,)))
    tracker = SFTracker(1)
    assert tracker.update(cc, d).accepted
    result = tracker.update(cc, d)
    assert result.accepted and result.index == 1
    assert result.scores[0] == 0.
    none = tracker.update(*example(signs=(1,)*3))
    assert not none.accepted and none.index == 1
    assert_array_equal(none.scores, np.zeros(3))
    assert tracker.update(cc, d).accepted


def test_rejection_preserves_last_success():
    cc, d = example()
    tracker = SFTracker(1)
    tracker.update(cc, d)
    tie = replace(d, dm_0k=(d.dm_0k[1], *d.dm_0k[1:]), dm_k0=(d.dm_k0[1], *d.dm_k0[1:]))
    same_spin = example(energies=(.1, .2, .2+5.e-8), groups=((0,), (1, 2)))[1]
    close = example(energies=(.1, .2, .2+1.e-11))[1]
    zero_fwd = replace(d, dm_0k=tuple(np.zeros_like(x) for x in d.dm_0k))
    zero_rev = replace(d, dm_k0=tuple(np.zeros_like(x) for x in d.dm_k0))
    opposite = replace(d, dm_k0=tuple(-x for x in d.dm_k0))
    for other in (tie, same_spin, close, zero_fwd, zero_rev, opposite):
        reject = tracker.update(cc, other)
        assert not reject.accepted and reject.index == 1
    retry = tracker.update(cc, d)
    assert retry.accepted and retry.index == 1
    assert_allclose(retry.scores[1], 1., rtol=0., atol=1.e-13)
    for other in (same_spin, close, zero_fwd, zero_rev):
        with pytest.raises(ValueError, match='isolated|vanishing'):
            SFTracker(1).update(cc, other)


def test_deferred_commit():
    cc, d = example()
    tracker = SFTracker(index=1)
    tracker.update(cc, d)
    new, p = example(.28)
    permuted = replace(p, dm_0k=p.dm_0k[1:]+p.dm_0k[:1], dm_k0=p.dm_k0[1:]+p.dm_k0[:1])
    with pytest.raises(ArithmeticError):
        with tracker.trial(new, permuted) as step:
            assert step.accepted and step.index == 0
            raise ArithmeticError('downstream solve failed')
    assert_allclose(tracker.update(cc, d).scores[1], 1., atol=1.e-13)
    with tracker.trial(new, permuted) as step:
        assert step.accepted and step.index == 0
    assert_allclose(tracker.update(new, permuted).scores[0], 1., atol=1.e-13)
    with pytest.raises(RuntimeError, match='changed'):
        with tracker.trial(cc, d):
            tracker.update(new, permuted)


def test_bad_inputs_and_stale_data():
    for index in (-1, True, 1.5):
        with pytest.raises(ValueError):
            SFTracker(index)
    for threshold in (False, True, 0., -1., 1.01, np.nan, 1j):
        with pytest.raises(ValueError):
            SFTracker(threshold=threshold)
    cc, d = example()
    with pytest.raises(ValueError, match='window'):
        SFTracker(3).update(cc, d)
    tracker = SFTracker(1)
    with pytest.raises(TypeError):
        tracker.update(cc, None)
    assert tracker.update(cc, d).accepted
    invalid = [replace(d, dm_0k=d.dm_k0), replace(d, dm_k0=d.dm_k0[:1]),
               replace(d, dm_0k=tuple(x.astype(complex) for x in d.dm_0k)),
               replace(d, dm_k0=tuple(np.full_like(x, np.nan) for x in d.dm_k0)),
               replace(d, pairs=replace(d.pairs, delta_ms=np.array([0, 1, 1]))),
               replace(d, pairs=replace(d.pairs, groups=((0, 1),))),
               replace(d, active=d.active[::-1])]
    for other in invalid:
        with pytest.raises(ValueError):
            tracker.update(cc, other)
    for field in ('left_residual', 'right_residual'):
        other = replace(d, pairs=replace(d.pairs, **{field: np.ones(3)}))
        with pytest.raises(RuntimeError, match='unconverged'):
            tracker.update(cc, other)
    alt, props = example(.5)
    with pytest.raises(ValueError, match='stale'):
        tracker.update(alt, d)
    alt.reference = 'ROHF'
    with pytest.raises(ValueError, match='same atoms'):
        tracker.update(alt, props)
    alt.reference = 'UHF'
    alt.mol.spin = 3
    with pytest.raises(ValueError, match='same atoms'):
        tracker.update(alt, props)
    cc.converged = False
    with pytest.raises(RuntimeError, match='converge'):
        tracker.update(cc, d)
    cc.converged = True
    assert_allclose(tracker.update(cc, d).scores[1], 1., atol=1.e-13)
