"""GPU static CIS response for a minimal control and a 6-31G held-out case."""
import numpy as np
import pytest

from benchmarks import cis_charge_control as bench, cis_charge_reference as control

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name', ['dimers', 'bent'])
def test_gpu_fixed_orbital_space(name):
    model = bench.CASES[name]
    cpu, gpu = control.reference(model), control.reference(model, gpu=True)
    for state in (0, 1, 2):
        for key in ('energy', 'gradient', 'hessian'):
            np.testing.assert_allclose(cpu[state][key], gpu[state][key], atol=1.e-8, rtol=0)
        if state:
            assert gpu[state]['backend'] == 'gpu'
            for key in ('prediction', 'estimate', 'orbital', 'c', 'domega'):
                np.testing.assert_allclose(cpu[state][key], gpu[state][key], atol=1.e-8, rtol=0)
