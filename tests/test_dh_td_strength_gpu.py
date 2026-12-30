"""A100 or other CUDA device, iterative GPU response against CPU dense roots."""
import numpy as np
import pytest

from benchmarks import dh_td_strength as bench
from benchmarks.dh_td_strength_orca import VECTORS, phase
from electrolites import dh_td_strength

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('case', [
    'cis-scs', 'triplet', 'cis-core', 'cis-ri-j', 'ucis-scs', 'ucis-ri-jk',
    'tda', 'td-forward', 'td-triplet', 'td-ri-jk', 'td-lc',
    'utda', 'utd-forward', 'utd-ri-j', 'utd-lc',
])
def test_gpu_moments(case):
    td, opts = bench.prepare(case)
    cpu = dh_td_strength.analyze(td, **opts, semiclassical=True)
    device, opts = bench.prepare(case, gpu=True, solver='iterative')
    assert isinstance(device._scf.mo_coeff[0], cp.ndarray)
    x, y = device.xy[0]
    assert isinstance(x[0], cp.ndarray)
    if not cpu['tda']:
        assert isinstance(y[0], cp.ndarray)
    gpu = dh_td_strength.analyze(device, **opts, semiclassical=True)
    assert gpu['doubles_result']['backend'] == gpu['backend'] == gpu['parent']['backend'] == 'gpu'
    assert gpu['doubles_result']['parent_fit'] == cpu['doubles_result']['parent_fit']
    assert max(gpu['root_residual']) < 2.e-8
    signs = phase(cpu, gpu)
    for reference, actual in ((cpu, gpu), (cpu['parent'], gpu['parent'])):
        for key in VECTORS:
            np.testing.assert_allclose(reference[key], actual[key]*signs[:, None],
                                       atol=1.e-7, rtol=0., err_msg=key)
            assert not np.shares_memory(gpu[key], gpu['parent'][key])
        for key in reference:
            if (key.startswith('f_') or key in ('energy', 'R_length', 'R_velocity', 'R_semiclassical',
                                                's2', 'spin_weight', 'correction')):
                np.testing.assert_allclose(reference[key], actual[key], atol=2.e-7, rtol=0., err_msg=key)
        direct = bench.expected(device, actual['energy'], actual['origin'])
        for key, value in direct.items():
            np.testing.assert_allclose(actual[key], value, atol=3.e-12, rtol=0., err_msg=key)
