"""A100 counts via fitted, conventional, projected and spin-adapted paths."""
import pytest
from numpy.testing import assert_array_equal
from benchmarks import uadc_count as bench, uadc_grad
from electrolites import uadc_count

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def nh2():
    return uadc_grad.reference(uadc_grad.radical())[0]


@pytest.mark.parametrize('kind,core', [('ip', None), ('ee', None), ('ea', None),
                                       ('ip', bench.ASYMMETRIC)])
@pytest.mark.parametrize('fit', [False, True])
def test_charged_or_valence(nh2, kind, core, fit):
    frozen = ((), ()) if core else bench.FROZEN
    result = bench.check(nh2, kind, core=core, frozen=frozen, fit=fit, gpu=True, sample=9)
    assert result['thresholds'] == 11


@pytest.mark.parametrize('both,corr', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('fit', [False, True])
def test_selected_core_holes(nh2, fit, both, corr):
    opts = dict(core=bench.ASYMMETRIC, fit=fit, correlate_core=corr, include_double_core=both)
    test = bench.check(nh2, 'ee', gpu=True, sample=12, block_size=3, **opts)
    assert test['thresholds'] == 14 and test['roots'] == (99 if both else 84)


@pytest.mark.parametrize('fit', [False, True])
def test_triplets_and_no_host_matvec(fit, monkeypatch):
    from electrolites import uadc_gpu
    mf = bench.rhf('water')
    a = bench.solve(mf, 'triplet', gpu=True, fit=fit)
    module = uadc_gpu._equations()[1]['ee']

    def forbidden(*args, **kwargs):
        raise AssertionError('counter should not generate sigma columns')

    with monkeypatch.context() as m:
        m.setattr(module, 'matvec', forbidden)
        cuts = cp.asarray([100., a.E[0]+1.e-5, .0, .0])
        result = uadc_count.below(a, cuts)
        assert result['backend'] == 'gpu' and result['triplet']
        assert_array_equal(result['count'], [65, 1, 0, 0])
        assert uadc_count.audit(a)['complete']
        with pytest.raises(MemoryError, match='workspace'):
            uadc_count.below(a, cuts, max_memory=.0001)


def test_molecular_spin_and_occupied_fit(nh2):
    a = bench.solve(nh2, 'ip', gpu=True)
    e = a.E[0]
    report = uadc_count.below(a, [e+1.e-5, 100.])
    assert_array_equal(report['alpha'], [0, 85])
    assert_array_equal(report['beta'], [1, 62])
    assert_array_equal(report['count'], [1, 147])
    a._adc_es.t2[0][1][0, 0, 0, 0] += .001
    with pytest.raises(ValueError, match='inconsistent'):
        uadc_count.below(a, .1)
