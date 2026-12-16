"""Dense projected core windows on the GPU against CPU and ORCA sticks."""
import numpy as np
import pytest

import electrolites
from benchmarks.xas import CASES, deviations, reference, response
from electrolites import xas

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', [
    'water-o-rhf-tda', 'water-o-rhf-td', 'h2co-c-rhf-td',
    'h2co-oc-pbe0-tda', 'water-o-pbe0-td',
])
def test_xas_gpu(name):
    electrolites.enable('xas')
    case = CASES[name]
    cpu = response(reference(name), case)
    gpu = response(reference(name, gpu=True), case)
    a = xas.analyze(cpu, case['window'])
    b = xas.analyze(gpu, case['window'])
    assert isinstance(gpu._scf.mo_coeff, cp.ndarray)
    assert gpu.xy is None and b['backend'] == 'gpu' and b['solver'] == 'dense'
    assert max(b['root_residual']) < 1e-9
    assert b['orbwin'] == a['orbwin']
    diff = deviations(b, a)
    assert diff['energy'] < 1e-7
    assert max(diff['f_length'], diff['f_velocity']) < 1e-7
    np.testing.assert_allclose(b['donor_weight'], a['donor_weight'], rtol=0, atol=1e-7)
    err = deviations(b, case)
    assert err['energy'] < (1e-8 if case['xc'] == 'rhf' else 5e-6)
    assert max(err['f_length'], err['f_velocity']) < (1e-8 if case['xc'] == 'rhf' else 1e-6)
