"""GPU RI-CIS(D) with native RHF/TDA and auxiliary integrals."""
import numpy as np
import pytest

import electrolites
from benchmarks.cis_d import compare, reference
from electrolites import cis_d

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('singlet', [True, False])
def test_gpu_ri_cis_d(singlet):
    electrolites.enable('cis_d')
    cpu = reference('water', singlet, False)
    gpu = reference('water', singlet, True)
    a = cis_d.analyze(cpu, auxbasis='def2-svp-ri')
    b = cis_d.analyze(gpu, auxbasis='def2-svp-ri', block_size=2)
    assert b['backend'] == 'gpu' and b['naux'] == a['naux']
    assert isinstance(gpu.xy[0][0], cp.ndarray)
    for key in ('components', 'external', 'internal', 'v3', 'direct', 'excitation'):
        np.testing.assert_allclose(b[key], a[key], atol=1e-7, rtol=0)
    err = compare('water', b)
    assert err.pop('components') < 5.2e-6
    assert err.pop('bare_cis') < 1e-8
    assert err.pop('channels') < 2.2e-7
    assert max(err.values()) < 3e-7
