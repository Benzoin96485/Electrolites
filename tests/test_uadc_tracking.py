"""Real UADC crossings, subspace gauge changes and rejection controls."""
from copy import copy
from itertools import combinations, permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import gto, scf
from scipy.linalg import polar

pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc import cpu  # noqa: E402
from benchmarks.uadc_population import control  # noqa: E402
from benchmarks.uadc_tracking import crossing, multiplet, nh2, nh3  # noqa: E402
from electrolites.uadc_tracking import UADCTracker, _isolated, _subspace  # noqa: E402


@pytest.fixture(scope='module')
def bend():
    return tuple(control(nh2(d), 'ee', nroots=5) for d in (98, 104))


@pytest.mark.parametrize('kind', ['ee', 'ip', 'ea', 'cvs-ip'])
@pytest.mark.parametrize('case', [crossing, multiplet])
def test_independent_controls(case, kind):
    result = case(kind)
    assert max(result['error'].values()) < 1.e-8
    if kind.startswith('cvs-'):
        assert .999 < result['core'] < 1.


def test_missing_root_retry_and_deferred_commit(bend):
    a, b = bend
    tracker = UADCTracker((2,))
    first = tracker.update(a)
    assert first.index == 2 and first.scores is None and first.rotation[0, 0] == 1.
    short = control(nh2(104), 'ee', nroots=3)
    failed = tracker.update(short)
    assert not failed.accepted and failed.index == 2 and failed.rotation is None
    assert failed.reason and failed.scores.max() < .01
    with pytest.raises(ArithmeticError):
        with tracker.trial(b) as trial:
            assert trial.index == 3 and trial.accepted
            raise ArithmeticError('downstream analysis failed')
    assert tracker.indices == (2,)
    actual = tracker.update(b)
    assert actual.index == 3 and actual.accepted
    assert_allclose(actual.overlaps, trial.overlaps, rtol=0., atol=1.e-12)
    with pytest.raises(RuntimeError, match='pending'):
        with tracker.trial(a):
            tracker.update(b)
    assert tracker.indices == (3,)


def test_snapshot_and_phase_transport():
    a = control(nh2(98), 'ee', nroots=5)
    tracker = UADCTracker((3, 2))
    es = a._adc_es
    before = (es.U.copy(), *[x.copy() for x in es.X])
    tracker.update(a)
    for x, y in zip(before, (es.U, *es.X), strict=True):
        assert_array_equal(x, y)
    es.U[:, 2] *= -1
    es.P, es.X = es.get_properties(5)
    for _ in range(2):
        c = tracker.update(a)
        assert c.accepted and c.indices == (3, 2)
        assert_allclose(c.rotation, np.diag([1., -1.]))
        assert_allclose(c.overlaps[[0, 1], [3, 2]], [1., -1.])


@pytest.mark.parametrize('kind', ['ee', 'ip', 'ea'])
def test_independent_mo_permutations_and_frozen_spaces(kind):
    a, b = nh2(98), nh2(98)
    for spin, occ in enumerate(b.mo_occ):
        order = np.r_[np.flatnonzero(occ == 1)[::-1], np.flatnonzero(occ == 0)[::-1]]
        phase = np.where((np.arange(len(occ))+spin) % 2, 1., -1.)
        b.mo_coeff[spin] = b.mo_coeff[spin][:, order]*phase
        b.mo_energy[spin] = b.mo_energy[spin, order]
    tracker = UADCTracker((0, 1, 2), threshold=1.)
    tracker.update(control(a, kind, nroots=5))
    second = tracker.update(control(b, kind, nroots=5))
    assert second.accepted and second.indices == (0, 1, 2)
    assert_array_equal(second.scores.diagonal(), np.ones(3))

    tracker = UADCTracker()
    for mf in (a, nh2(104)):
        chosen = tracker.update(control(mf, kind, frozen=([0], [0, 1, 6])))
        assert chosen.accepted and chosen.index == 0
    assert chosen.scores[0, 0] > .99


def _h2(basis='sto-3g', offset=0.):
    mol = gto.M(atom=[('H', (offset, 0., 0.)), ('H', (offset, 0., .74))],
                basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()


def test_spin_dark_transition_rectangular_overlap_and_weak_step():
    tracker = UADCTracker()
    a = control(_h2(), 'ee', nroots=2)
    assert a._adc_es.P[0] < 1.e-12
    assert tracker.update(a).weights[0] > .9
    b = control(_h2('6-31g'), 'ee', nroots=2)
    c = tracker.update(b)
    assert c.accepted and c.index == 0 and .85 < c.scores[0, 0] < .91
    assert c.scores[0, 1] < 1.e-10
    rejected = tracker.update(control(_h2(offset=16.), 'ee', nroots=2))
    assert not rejected.accepted and rejected.scores.max() < .01
    assert_allclose(tracker.update(a).scores[0, 0], c.scores[0, 0], atol=1.e-12)


@pytest.mark.parametrize('kind', ['ee', 'ip', 'ea'])
def test_degenerate_rotation_and_unresolved_member(kind):
    ee = kind == 'ee'
    ix = (4, 5) if ee else (0, 1)
    count = 8 if ee else 4
    ref = control(nh3(0.) if ee else _h2(), kind, nroots=count)
    with pytest.raises(ValueError, match='degenerate'):
        UADCTracker(ix).update(ref)
    with pytest.raises(ValueError, match='degenerate'):
        UADCTracker(ix[:1], subspace=True).update(ref)
    tracker = UADCTracker(ix, subspace=True, threshold=1.)
    assert tracker.update(ref).index is None
    es = ref._adc_es
    rotation = np.array([[.6, -.8], [.8, .6]])
    es.U[:, ix] = es.U[:, ix] @ rotation
    es.P, es.X = es.get_properties(count)
    for _ in range(2):
        choice = tracker.update(ref)
        assert choice.accepted and choice.indices == ix
        assert_array_equal(choice.principal_cosines, [1., 1.])
        assert_allclose(choice.rotation, rotation.T, rtol=0., atol=1.e-11)
    if ee:
        isolated = UADCTracker((4,))
        isolated.update(control(nh3(.04), kind, nroots=count))
        assert not isolated.update(ref).accepted


def test_weak_satellite_and_low_weight_threshold(bend):
    cvs = control(nh2(98), 'cvs', nroots=6)
    assert 0. < cvs._adc_es.P[5] < .001
    with pytest.raises(ValueError, match='weight'):
        UADCTracker((5,)).update(cvs)
    tracker = UADCTracker((0, 1))
    tracker.update(cvs)
    choice = tracker.update(cvs)
    assert choice.accepted and (choice.scores[:, 2:] == 0.).all()
    # Very low oscillator strength is compatible with large one-body weight.
    assert bend[0]._adc_es.P[3] < .001
    assert UADCTracker((3,)).update(bend[0]).weights[3] > .9


def test_global_assignment_against_exhaustive_permutations():
    # Both rows prefer column zero. The optimum is not a greedy match.
    assert _isolated(np.array([[.95, .91], [.90, .70]]), .5, 1.e-8) == (1, 0)
    assert _isolated(np.array([[.9, .8], [.8, .7]]), .5, 1.e-8) is None
    assert _isolated(np.array([[.9, .9-1.e-10]]), .5, 1.e-8) is None
    assert _isolated(np.ones((2, 1)), .5, 1.e-8) is None
    rng = np.random.default_rng(4096)
    for _ in range(50):
        scores = rng.uniform(size=(3, 5))
        options = [(sum(scores[range(3), p]), p) for p in permutations(range(5), 3)
                   if min(scores[range(3), p]) >= .5]
        actual = _isolated(scores, .5, 1.e-10)
        assert actual == (max(options)[1] if options else None)


def test_nonorthogonal_subspace_rank_and_incomplete_multiplet():
    # In this embedding the previous span is exactly the first two axes.
    # Duplicate columns cannot generate a second direction even though
    # each separately projects perfectly.
    x = np.array([[1., 1., .1], [0., 0., .8], [0., 0., .1]])

    def choose(y, groups=((0,), (1,), (2,))):
        return _subspace(y[:2], y.T @ y, groups, .001, .5, 1.e-8)

    assert choose(x) is None  # two equivalent subsets
    assert choose(x[:, :2], ((0, 1),)) is None  # rank one
    assert choose(x, ((0, 1, 2),)) is None  # cannot split the triplet
    x[:, 1] = [0., 0., 1.]
    ix, rotation, cosines = choose(x)
    assert ix == (0, 2)
    q = polar(x[:, ix])[0]
    assert_allclose(cosines, np.linalg.svd(q[:2], compute_uv=False), atol=1.e-12)
    assert_allclose(q[:2] @ rotation, (q[:2] @ rotation).T, atol=1.e-12)
    assert np.linalg.eigvalsh(q[:2] @ rotation).min() > .95
    # The same two directions under an arbitrary orthogonal mixing.
    r = np.array([[.8, -.6], [.6, .8]])
    x[:, ix] = x[:, ix] @ r
    ix2, other, s = choose(x, (ix, (1,)))
    assert ix == ix2
    assert_allclose(s, cosines, atol=1.e-12)
    assert_allclose(r @ other, rotation, atol=1.e-12)


@pytest.mark.parametrize('kwargs', [
    {'indices': i} for i in (None, 1, (), (2, 2), (-1,), (True,), (0.,))
] + [{'subspace': 1}, {'threshold': 0.}, {'threshold': 1.01}, {'threshold': True},
     {'min_weight': 0.}, {'core_threshold': 1.2}, {'ambiguity_tol': np.nan},
     {'degeneracy_tol': np.inf}, {'degeneracy_tol': -1.e-9}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        UADCTracker(**kwargs)


def test_refuse_stale_or_inconsistent_solutions(bend):
    a = bend[0]
    tracker = UADCTracker()
    tracker.update(a)
    with pytest.raises(TypeError):
        tracker.update(a._scf)
    with pytest.raises(ValueError, match='indices'):
        UADCTracker((6,)).update(a)
    with pytest.raises(ValueError, match='sector'):
        tracker.update(control(a._scf, 'ip'))
    with pytest.raises(RuntimeError, match='kernel'):
        tracker.update(cpu(a._scf, 'ee', None))
    approximate = cpu(a._scf, 'ee', None, True)
    approximate.kernel(nroots=2)
    with pytest.raises(ValueError, match='approx_trans_moments'):
        tracker.update(approximate)
    bad = copy(a)
    es = bad._adc_es = copy(a._adc_es)
    es.E = es.E + .01
    with pytest.raises(RuntimeError, match='residual'):
        tracker.update(bad)
    es.E = a._adc_es.E
    es.P = es.P + .01
    with pytest.raises(ValueError, match='strengths'):
        tracker.update(bad)
    es.X = (es.X[0].astype(complex), es.X[1])
    with pytest.raises(ValueError, match='real'):
        tracker.update(bad)
    assert tracker.update(a).scores[0, 0] == 1.


def test_native_pyscf_kernel_with_buffer_roots():
    # The native Davidson window need not match a dense submatrix cutoff.
    # Six roots include both crossing states in PySCF 2.13.0.
    tracker = UADCTracker((2, 3))
    for angle, targets in ((98, (2, 3)), (104, (3, 2))):
        adc = cpu(nh2(angle), 'ee', None)
        adc.conv_tol, adc.tol_residual = 1.e-11, 1.e-6
        adc.kernel(nroots=6)
        choice = tracker.update(adc)
        assert choice.accepted and choice.indices == targets
    assert min(choice.scores[[0, 1], targets]) > .99



def test_subspace_search_against_direct_enumeration():
    # Random nonorthogonal columns, with arbitrary mixing in the old span.
    rng = np.random.default_rng(137)
    for _ in range(12):
        x = rng.normal(size=(9, 7))
        q, _ = np.linalg.qr(rng.normal(size=(9, 3)))
        best = []
        for subset in combinations(range(7), 3):
            p, _ = np.linalg.qr(x[:, subset])
            best.append((np.linalg.svd(q.T @ p, compute_uv=False)[-1], subset))
        target, expected = max(best)
        groups = tuple((i,) for i in range(7))
        ix, r, s = _subspace(q.T @ x, x.T @ x, groups, 1.e-3, .01, 1.e-10)
        assert ix == expected
        assert_allclose(s[-1], target, atol=1.e-12, rtol=0.)
        aligned = q.T @ polar(x[:, ix])[0] @ r
        assert_allclose(aligned, aligned.T, atol=1.e-12, rtol=0.)
        assert_allclose(np.linalg.eigvalsh(aligned)[::-1], s, atol=1.e-12, rtol=0.)
