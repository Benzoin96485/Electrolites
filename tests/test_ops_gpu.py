"""CPU/GPU agreement of multipolar and finite-wavelength absorption."""
import numpy as np
import pytest

import electrolites
from benchmarks.ops import CASES, build_reference, calculate

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', [
    'water-o-rhf-tda', 'water-o-pbe0-td', 'h2co-oc-rhf-td',
    'water-o-rhf-tda-valence',
])
def test_ops_gpu(name):
    electrolites.enable('ops')
    case = CASES[name]
    cpu = calculate(build_reference(case), case)
    mf = build_reference(case, gpu=True)
    assert isinstance(mf.mo_coeff, cp.ndarray)
    gpu = calculate(mf, case)
    assert gpu['backend'] == 'gpu'
    assert gpu['angular_points'] == 110
    assert max(gpu['root_residual']) < 1e-9
    for k in cpu:
        if k == 'energy' or k.startswith('f_'):
            np.testing.assert_allclose(cpu[k], gpu[k], rtol=0, atol=1e-7, err_msg=k)
    np.testing.assert_allclose(gpu['f_semiclassical'], case['f_semiclassical'],
                               atol=1e-6, rtol=0)
