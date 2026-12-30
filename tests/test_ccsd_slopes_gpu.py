"""A100 checks of real-Jacobian CCSD frequency derivatives."""
import json

import pytest

from benchmarks import ccsd_slopes as check


cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')


@pytest.mark.parametrize('kind,fit', [('rhf', False), ('rhf', True), ('uhf', True), ('rohf', True)])
def test_slopes_on_device(kind, fit):
    a, b = check.compare(kind, fit, gpu=True)
    assert b['device'] and not a['device']
    assert max(a['residual'], b['residual']) < 1.e-8
    assert max(a['defect'], b['defect']) < 1.e-7
    print(json.dumps(b))
    for k, delta in b['errors'].items():
        assert delta < 2.e-7*max(1., b['scales'][k]), (k, delta, b['scales'][k])


def test_resonances_on_device():
    for r in check.poles(gpu=True):
        print(json.dumps(r))
        assert r['method'] == 'gpu' and r['residual'] < 1.e-10
        assert max(r['lr'], r['eom'], r['beta']) < 2.e-7
