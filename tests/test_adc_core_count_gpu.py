"""RHF CVS ranks via non-prefix orbitals and both ground-state models."""
import numpy as np
import pytest

from benchmarks import adc_core_count as bench, radc_cvs
from electrolites import radc_count

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module')
def water():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    return radc_cvs.reference()


@pytest.mark.parametrize('kind', ['ip', 'ee'])
@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('corr,both', [(True, True), (False, False)])
def test_non_prefix(water, kind, fit, corr, both):
    info = bench.check(water, kind, (1, 3), (0, 6), fit=fit, both=both, corr=corr, gpu=True)
    assert info['cuts'] >= 7


@pytest.mark.parametrize('kind', ['ip', 'ee'])
def test_empty_doubles(water, kind):
    a = bench.solver(water, kind, (0,), (1, 2, 3, 4), False, False, False, True)
    result = radc_count.audit(a)
    assert result['complete'] and np.isinf(result['counts']['pole_gap']).all()
    a._adc_es.cvs_core_orbitals = (1,)
    with pytest.raises(ValueError, match='orbitals changed'):
        radc_count.audit(a)
