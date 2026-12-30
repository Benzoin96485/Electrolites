"""Physical multiplicities from explicit spin-orbital and determinant spectra."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from pyscf.adc import radc, uadc

from benchmarks import uadc_count as bench, uadc_grad
from electrolites import radc_count, radc_triplet, uadc_count


@pytest.fixture(scope='module')
def nh2():
    return uadc_grad.reference(uadc_grad.radical())[0]


@pytest.mark.parametrize('kind,core', [('ip', None), ('ea', None), ('ee', None), ('ip', bench.CORE)])
@pytest.mark.parametrize('fit', [False, True])
def test_full_spin_spectra(nh2, kind, core, fit):
    frozen = ((), ()) if core else bench.FROZEN
    run = bench.check(nh2, kind, core=core, frozen=frozen, fit=fit)
    assert run['thresholds'] > 10 and run['min_pole'] > 1.e-9


@pytest.mark.parametrize('name', ['water', 'lih', 'ammonia', 'methylene'])
def test_triplet_determinants(name):
    result = bench.check(bench.rhf(name), 'triplet')
    assert result['min_schur'] > 1.e-9


@pytest.mark.parametrize('frozen', [(), (0,), (0, 3)])
def test_decompose_ms_zero(frozen):
    """S=2 has no singles. Each pair of distinct holes and particles contributes once."""
    mf = bench.rhf()
    from electrolites.adc_vibration import _solve
    # With o=3, v=2 use the local packed-pair guard on both CPU
    # solvers. Native PySCF 2.13 would unpack the occupied axis.
    singlet = _solve(mf, False, list(frozen) or None, 1, 'cpu', None, 1.e-9)
    triplet = bench.solve(mf, 'triplet', frozen=(frozen, frozen))
    full = _solve(mf.to_uhf(), True, (frozen, frozen), 1, 'cpu', None, 1.e-9)
    eps, occ = mf.mo_energy.copy(), mf.mo_occ.copy()
    e = eps[np.delete(np.flatnonzero(occ > 0), list(frozen))]
    v = eps[occ == 0]
    i, j = np.tril_indices(len(e), -1)
    a, b = np.tril_indices(len(v), -1)
    d = ((v[a]+v[b])[:, None]-(e[i]+e[j])).ravel()
    cuts = np.r_[np.linspace(.021, 47.2, 61), 99., .021]
    total = uadc_count.below(full, cuts, block_size=1)['count']
    s = radc_count.below(singlet, cuts, block_size=2)['count']
    t = uadc_count.below(triplet, cuts, block_size=4)['count']
    quintet = np.searchsorted(np.sort(d), cuts)
    assert_array_equal(total, s+t+quintet)
    assert quintet.max() == len(d) > 0


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_resolved_and_missing(nh2, kind):
    a = bench.solve(nh2, kind)
    es = a._adc_es
    energies = np.sort(np.concatenate(bench.dense(nh2, kind)))
    # Counting must not use the original Krylov space or the reported vector count.
    es.U = a.U = None
    es.E = energies[[2, 0, 3, 1]]
    full = uadc_count.audit(a)
    assert full['complete']
    assert_array_equal(full['order'], [1, 3, 0, 2])
    low = uadc_count.audit(a, nroots=2)
    assert low['complete']
    assert_array_equal(low['order'], [1, 3])
    assert_array_equal(low['counts']['count'], [0, 1, 1, 2])
    es.E = energies[[0, 1, 3]]
    incomplete = uadc_count.audit(a, margin=1.e-7)
    assert not incomplete['complete']
    assert_array_equal(incomplete['matches'], [True, True, False])
    assert_array_equal(incomplete['expected'][-1], [2, 3])
    assert_array_equal(incomplete['observed'][-1], [3, 4])
    assert_array_equal(uadc_count.below(a, energies[1]+1.e-6)['count'], [2])


def test_degenerate_window_and_poles():
    mf = bench.rhf('ammonia')
    with pytest.warns(RuntimeWarning, match='degenerate'):
        a = radc_triplet.solve(mf, 2, frozen=1)
    report = uadc_count.audit(a)
    assert not report['complete']
    assert_array_equal(report['observed'][-1], [1, 3])
    a.kernel(nroots=3)
    assert uadc_count.audit(a)['complete']
    assert_array_equal(uadc_count.audit(a, nroots=2)['order'], [0, 1, 2])
    for bad in (True, 0, 4, 1.5):
        with pytest.raises(ValueError, match='nroots'):
            uadc_count.audit(a, nroots=bad)
    es = a._adc_es
    eps, n = es.mo_energy_a, es._nocc[0]
    pole = eps[n]+eps[n+1]-eps[0]-eps[1]
    with pytest.raises(ValueError, match='doubles pole'):
        uadc_count.below(a, [0., pole])
    with pytest.raises(ValueError, match='ADC root'):
        uadc_count.below(a, es.E[0])
    one = bench.solve(bench.rhf('hydrogen'), 'triplet')
    assert np.isinf(uadc_count.below(one, .1)['pole_gap'][0])
    assert uadc_count.audit(one)['complete']


def test_rank_guard_on_unphysical_rhf_root():
    mf = bench.rhf('lih')
    a = radc.RADC(mf)
    a.method_type, a.compute_properties = 'ee', False
    a.kernel(nroots=1)
    assert radc_count.audit(a)['complete']
    a._adc_es.E = np.array([.81269943])
    report = radc_count.audit(a)
    assert not report['complete']
    assert_array_equal(report['observed'], [[5, 5]])


def test_invalid_state(nh2):
    with pytest.raises(TypeError):
        uadc_count.below(object(), .2)
    with pytest.raises(RuntimeError, match='kernels'):
        uadc_count.below(uadc.UADC(nh2), .2)
    a = bench.solve(nh2, 'ee')
    for z in ([], [.3, np.nan], [[.1]], [True], [1.j], ['.2']):
        with pytest.raises(ValueError):
            uadc_count.below(a, z)
    for kv in (dict(tolerance=0.), dict(block_size=False), dict(block_size=3.2),
               dict(max_memory=np.inf), dict(tolerance=True)):
        with pytest.raises(ValueError):
            uadc_count.below(a, .5, **kv)
    with pytest.raises(MemoryError):
        uadc_count.below(a, .5, max_memory=.0001)
    for margin in (True, np.inf, 0.):
        with pytest.raises(ValueError, match='margin'):
            uadc_count.audit(a, margin=margin)
    drift = copy(a)
    drift.with_df = object()
    with pytest.raises(ValueError, match='changed'):
        uadc_count.below(drift, .5)
    changed = copy(a)
    changed._adc_es = copy(a._adc_es)
    changed._adc_es.mo_energy_a = changed._adc_es.mo_energy_a+.1
    with pytest.raises(ValueError, match='unchanged'):
        uadc_count.below(changed, .5)
    a.method = 'adc(3)'
    with pytest.raises(NotImplementedError, match='UADC'):
        uadc_count.below(a, .5)
