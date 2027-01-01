"""Schur systems, ordered dipoles and reconstructed ADC response vectors on CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_df, adc_hyperpolarizability as bench
from electrolites import adc_ee, adc_hyperpolarizability as hp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name,fit', [('water', False), ('lih', True), ('frozen', True)])
def test_explicit(name, fit):
    data = bench.determinants(name, fit, gpu=True)
    assert data['tensor'] < 1.e-8 and data['field'] < 2.e-6


@pytest.mark.parametrize('fit', [False, True])
def test_device_path(monkeypatch, fit):
    mf, frozen = bench.ap.molecule('frozen')
    options = dict(freq=[(.11+.007j, -.03+.01j), (0., 0.), (.035, .035)],
                   batch_size=2, frozen=frozen, auxbasis=adc_df.RI if fit else None)
    ref = hp.run(mf, **options)
    orig, pair = cp.linalg.solve, hp.esa._pair
    batches, contractions = [], []

    def check(a, b):
        assert isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray)
        if a.dtype.kind == 'c':
            assert a.shape[1] == ref.metadata['singles'] and b.shape[-1] == 3
            batches.append(len(a))
        return orig(a, b)

    def check_pair(bra, ket, t, s, xp):
        assert xp is cp
        assert all(isinstance(x, cp.ndarray) for z in (bra, ket) for x in (*z.single, *z.double))
        contractions.append(1)
        return pair(bra, ket, t, s, xp)

    def forbidden(*args, **kwargs):
        raise AssertionError('requested the host ADC solver or an eigenvector')

    monkeypatch.setattr(cp.linalg, 'solve', check)
    monkeypatch.setattr(hp.esa, '_pair', check_pair)
    monkeypatch.setattr(adc_ee, '_RADC', forbidden)
    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    actual = hp.run(mf, gpu=True, **options)
    assert actual.backend == 'gpu' and actual.metadata['fitted'] is fit
    assert actual.metadata['solves'] == (6, 1, 4)
    assert batches == [2, 2, 2, 1, 2, 2] and contractions
    assert max(actual.residual.ravel()) < 1.e-10
    for name in ('terms', 'beta', 'parallel', 'dipole'):
        value = getattr(actual, name)
        assert isinstance(value, np.ndarray)
        assert_allclose(value, getattr(ref, name), atol=1.e-9, rtol=0.)


def test_complex_responsefun():
    mf, _ = bench.ap.molecule('water')
    r = hp.run(mf, (.5, .5), damping=.01, gpu=True)
    assert_allclose(r.parallel, [-5.831754917160431-2.910675463334427j], atol=1.e-8, rtol=0.)
