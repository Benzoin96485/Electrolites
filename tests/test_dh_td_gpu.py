"""Native GPU RKS response and RI doubles corrections."""
import numpy as np
import pytest

import electrolites
from benchmarks.dh_td import compare, molecule, response
from electrolites import dh_td

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('model,tda,singlet', [
    ('B2PLYP', False, False), ('PBE-QIDH-ORCA7', True, True),
])
def test_gpu_doubles(model, tda, singlet):
    electrolites.enable('dh_td')

    def solve(gpu):
        mf = dh_td.reference(molecule('water-rhf-tda'), model, gpu=gpu)
        mf.grids.level = 3
        mf.small_rho_cutoff = 0
        mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
        td = response(mf, singlet, tda, gpu)
        if gpu:
            assert isinstance(td.xy[0][0], cp.ndarray)
        return dh_td.analyze(td, model, auxbasis='def2-svp-ri', block_size=2)

    cpu, gpu = solve(False), solve(True)
    assert gpu['backend'] == 'gpu' and cpu['backend'] == 'cpu'
    for key in ('components', 'external', 'internal', 'v3', 'uncorrected', 'excitation'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-7, rtol=0)
    errors = compare('water', gpu)
    assert errors.pop('parent') < 4e-7
    assert errors.pop('terms', 0.) < 5.5e-6
    assert max(max(values.values()) for values in errors.values()) < 4e-7
