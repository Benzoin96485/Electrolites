"""Physical spin sectors, adaptive windows and signed EE transitions."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import dft, scf
from pyscf.adc import uadc_amplitudes

from benchmarks import adc_ee as controls
from benchmarks import radc_grad, radc_triplet, uadc_grad
from electrolites import adc_ee, adc_ops, radc_count, uadc_count


@pytest.fixture(scope='module')
def water():
    return radc_grad.reference(radc_grad.water())[0]


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('jk,fit', [(False, False), (False, True), (True, False), (True, True)])
def test_determinants_and_ambiguous_packing(mode, jk, fit):
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical(), jk=jk)[0]
        frozen = ((0, 1), ())
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=jk)[0]
        frozen = (0, 3)
    row = controls.check(mf, 4, frozen, fit=fit, triplet=mode == 'triplet')
    assert row['energy'] < 1.e-10


def test_outcore_single_like_virtual():
    # Fitted SCF + conventional correlation forces the HDF5 ladder.
    fn = uadc_amplitudes.contract_ladder_antisym
    mf = uadc_grad.reference(uadc_grad.radical(), jk=True)[0]
    row = controls.check(mf, 4, ((0, 6), (0, 1)))
    assert row['transition'] < 1.e-9
    assert uadc_amplitudes.contract_ladder_antisym is fn


@pytest.mark.parametrize('triplet', [False, True])
def test_group_completion(triplet):
    mf = radc_triplet.reference('ammonia' if triplet else 'lih')
    n = 2 if triplet else 6
    opts = dict(frozen=int(triplet), triplet=triplet)
    a = adc_ee.solve(mf, n, **opts)
    assert a.requested_nroots == n and len(a.E) == n+1
    assert len(a.window_sizes) == 2 and a.window_sizes[0] == n
    assert a.rank_check['complete'] and a.rank_check['counts']['backend'] == 'cpu'
    assert_allclose(a.E[n], a.E[n-1], atol=1.e-10, rtol=0.)
    assert len(a.P) == len(a.residual) == a.U.shape[1] == len(a.E)
    assert_array_equal(a.rank_check['observed'][-1], [n-1, n+1])
    if triplet:
        assert not a.truncated_multiplet and len(a.spin_channels) == n+1
        assert_allclose(a.P, 0., atol=1.e-20)
        assert len(a.X[0]) == len(a.X[1]) == n+1
        assert uadc_count.audit(a)['complete']
    else:
        assert a.E[5] > .82 and a.E[4] < .8
        assert len(a.X) == n+1
        assert radc_count.audit(a)['complete']
        adc_ops.analyze(a, group_degenerate=True)
    with pytest.raises(RuntimeError, match='spectral ranks disagree'):
        adc_ee.solve(mf, n, max_roots=n, **opts)


@pytest.mark.parametrize('uhf', [False, True])
def test_exact_but_incomplete_eigenpairs(monkeypatch, uhf):
    mf = (uadc_grad.reference(uadc_grad.radical())[0] if uhf
          else radc_grad.reference(radc_grad.water())[0])
    complete = adc_ee.solve(mf, 5)
    solve = adc_ee._solve

    def missed(mf, uhf, frozen, nroots, *opts):
        if nroots != 3:
            return solve(mf, uhf, frozen, nroots, *opts)
        # Exact eigenpairs 1, 3 and 4, with the second state absent.
        a, es = copy(complete), copy(complete._adc_es)
        a._adc_es = es
        sel = [0, 2, 3]
        es.E, es.P, es.U = es.E[sel], es.P[sel], es.U[:, sel]
        es.X = tuple(x[sel] for x in es.X) if uhf else es.X[sel]
        es.conv, es.residual = es.conv[sel], es.residual[sel]
        return a

    monkeypatch.setattr(adc_ee, '_solve', missed)
    raw = adc_ee.solve(mf, 3, verify_count=False)
    assert raw.rank_check is None and raw.window_sizes == (3,)
    assert_allclose(raw.E, complete.E[[0, 2, 3]])
    a = adc_ee.solve(mf, 3)
    assert a.window_sizes == (3, 4) and len(a.E) == 3
    assert_allclose(a.E, complete.E[:3], atol=1.e-11, rtol=0.)
    assert_allclose(a.P, complete.P[:3], atol=1.e-9, rtol=0.)
    adc_ops.analyze(a)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('both', [False, True])
def test_core_triplets(water, fit, both):
    controls.core_check(water, (1, 3), (0, 6), corr=not both, both=both, fit=fit, gpu=False)


@pytest.mark.parametrize('kwargs', [
    dict(nroots=0), dict(nroots=True), dict(nroots=66), dict(max_roots=0),
    dict(max_roots=1.), dict(verify_count=0), dict(tol_residual=np.nan),
    dict(margin=1.e-10), dict(margin=np.inf), dict(gpu=1), dict(auxbasis=''),
    dict(triplet='no'), dict(frozen=True), dict(frozen=[7]), dict(frozen=[1, 1]),
    dict(frozen=(5, 6)), dict(frozen=5)])
def test_invalid_window(water, kwargs):
    with pytest.raises((TypeError, ValueError)):
        adc_ee.solve(water, **kwargs)


def test_invalid_reference(water):
    with pytest.raises(NotImplementedError, match='RHF'):
        adc_ee.solve(dft.RKS(water.mol))
    with pytest.raises(RuntimeError, match='converge'):
        adc_ee.solve(scf.RHF(water.mol))
    with pytest.raises(ValueError, match='RHF'):
        adc_ee.solve(water.to_uhf(), triplet=True)
    mf = water.copy()
    mf.mo_coeff = mf.mo_coeff.astype(complex)
    with pytest.raises(ValueError, match='real'):
        adc_ee.solve(mf)
    mf = water.copy()
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[:, [1, 2]] = mf.mo_coeff[:, [2, 1]]
    with pytest.raises(ValueError, match='canonical'):
        adc_ee.solve(mf)
