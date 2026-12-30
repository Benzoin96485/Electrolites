"""Physical-level counts from the full ADC action versus Schur complements."""
from copy import copy

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.adc import radc

from electrolites import radc_count
from electrolites._radc_space import _Space


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H 0 -.75 .53; H 0 .72 .56', basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-13)


def solve(mf, kind, frozen=None):
    a = radc.RADC(mf, frozen=frozen)
    a.method_type = kind
    a.compute_properties = False
    a.approx_trans_moments = True
    a.kernel(nroots=2)
    return a


def physical(es, eris):
    """Diagonalize the full redundant PySCF action after a spin projection."""
    space = _Space.valence(es.method_type, es._nocc, es._nvir)
    action, diag = es.gen_matvec(eris=eris)
    m = np.array([space.reduce(action(space.expand(v))) for v in np.eye(space.size)])
    np.testing.assert_allclose(m, m.T, atol=1.e-11)
    return np.linalg.eigvalsh(m), diag[space.first]


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
@pytest.mark.parametrize('frozen', [None, 1, [0, 6]])
def test_counts_without_ritz_vectors(water, kind, frozen):
    adc = solve(water, kind, frozen)
    es = adc._adc_es
    w, poles = physical(es, adc.transform_integrals())
    # Include interleaved thresholds above the first bare pole. Some
    # doubled configurations are exactly degenerate or decoupled.
    z = np.unique(np.r_[np.linspace(w.min()-.006, w.max()+.003, 82), w[0]+np.array([-.0001, .0001])])
    assert np.min(abs(z[:, None]-w)) > 1.e-8
    assert np.min(abs(z[:, None]-poles)) > 1.e-8
    # Deliberately hide the actual roots and vectors from the count.
    adc = copy(adc)
    adc._adc_es = copy(es)
    adc._adc_es.E = adc._adc_es.U = None
    for size in (1, 4):
        report = radc_count.below(adc, z[::-1], block_size=size)
        np.testing.assert_array_equal(report['count'], np.searchsorted(w, z[::-1]))
        np.testing.assert_array_equal(report['poles_below'], np.searchsorted(np.sort(poles), z[::-1]))
        assert report['backend'] == 'cpu'
    with pytest.raises(ValueError, match='pole'):
        radc_count.below(adc, poles[0])
    with pytest.raises(ValueError, match='root'):
        radc_count.below(adc, w[0])


def test_count_guards(water):
    with pytest.raises(RuntimeError, match='kernel'):
        radc_count.below(radc.RADC(water), .2)
    a = solve(water, 'ee')
    for cuts in [[], np.nan, .5j, [.1, np.inf], [[.4]], [False], '1.']:
        with pytest.raises(ValueError, match='thresholds'):
            radc_count.below(a, cuts)
    for kw in [dict(max_memory=-1.), dict(block_size=True), dict(tolerance=np.nan)]:
        with pytest.raises(ValueError):
            radc_count.below(a, .2, **kw)
    with pytest.raises(MemoryError):
        radc_count.below(a, .2, max_memory=.0001)
    a.method_type = 'ip'
    with pytest.raises(NotImplementedError):
        radc_count.below(a, .2)


@pytest.mark.parametrize('kind', ['ip', 'ee', 'ea'])
def test_fitted_control(water, kind):
    a = radc.RADC(water).density_fit(auxbasis='weigend')
    a.method_type = kind
    a.compute_properties = False
    a.kernel(nroots=3)
    energy = a._adc_es.E
    cuts = np.r_[energy[0]-.01, .5*(energy[1:]+energy[:-1])]
    report = radc_count.below(a, cuts)
    np.testing.assert_array_equal(report['count'], [0, 1, 2])
    a.with_df = None
    with pytest.raises(ValueError, match='changed'):
        radc_count.below(a, cuts)



def test_lithium_hydride_pole():
    """The physical sixth and seventh roots form a pair above the 0.81269943 pole."""
    from benchmarks.radc_lowest import lithium_hydride
    data = lithium_hydride()
    np.testing.assert_array_equal(data['counts'], [5, 5, 7])
    np.testing.assert_allclose(data['determinant'][5:7], .8211419900, atol=1.e-9, rtol=0.)


def test_nonphysical_input(water):
    from electrolites.adc_population import _check_roots

    a = solve(water, 'ee')
    es = a._adc_es
    offset = es._nocc*es._nvir
    es.U[offset+1, 1] += .1
    with pytest.raises(ValueError, match='pair symmetry'):
        _check_roots(es, (1,))
