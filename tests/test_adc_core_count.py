"""Independent core counts in two spin bases and at both double-hole boundaries."""
import numpy as np
import pytest

from benchmarks import adc_core_count as bench, radc_cvs, uadc_grad
from electrolites import radc_count, uadc_count


@pytest.fixture(scope='module')
def water():
    return radc_cvs.reference()


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('kind,both', [('ip', True), ('ee', True), ('ee', False)])
def test_frozen_prefix(water, kind, both, fit):
    info = bench.check(water, kind, (1, 2), (0, 6), fit=fit, both=both, corr=kind == 'ip')
    assert info['cuts'] >= 7


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('both', [False, True])
def test_open_shell(fit, both):
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    info = bench.check(mf, 'ee', fit=fit, both=both)
    assert info['levels'] == (66 if both else 60)
    a = bench.solver(mf, 'ee', (0,), (), fit, both, False, False)
    assert uadc_count.audit(a)['complete']
    with pytest.raises(TypeError, match='restricted'):
        radc_count.audit(a)


def test_validation(water):
    a = bench.solver(water, 'ip', (0,), (), False, True, True, False)
    info = radc_count.audit(a)
    assert info['complete'] and info['counts']['cvs']
    a.ncvs = 2
    with pytest.raises(ValueError, match='selection'):
        radc_count.below(a, 1.)
    b = bench.solver(water, 'ee', (0,), (), False, False, False, False)
    assert radc_count.audit(b)['complete']
    with pytest.raises(TypeError, match='UADC'):
        uadc_count.audit(b)
    b._adc_es.t2[0][0, 0] = np.nan
    with pytest.raises(ValueError, match='MP1'):
        radc_count.below(b, 1.)
