"""Scalar-ECP population response evaluated on the device at fixed roots."""
from copy import copy

import numpy as np
import pytest

from benchmarks import excited_population_ecp as native
from electrolites import excited_population as ep
from test_excited_population_ecp import METHODS, compact, sample

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['rbh-tda', 'teh2-rpa', 'teh2p-rpa', 'hgh2-tda',
                                  'pbe', 'pbe0', 'tpss'])
def test_population_gpu(name):
    if '-' in name:
        td = native.solve(name)
    else:
        closed = name == 'pbe0'
        td = sample(compact(int(not closed)), name, name != 'pbe', triplet=closed,
                    frozen=1 if name == 'tpss' else None)
    gpu = copy(td)
    gpu._scf = td._scf.to_gpu()
    cpu_d = ep.densities(td, relaxed=True)
    gpu_d = ep.densities(gpu, relaxed=True)
    assert gpu_d['backend'] == 'gpu'
    largest = 0.
    for key, value in cpu_d.items():
        if isinstance(value, np.ndarray):
            assert isinstance(gpu_d[key], cp.ndarray)
            d = gpu_d[key].get()
            np.testing.assert_allclose(d, value, atol=5.e-8, rtol=1.e-8, err_msg=key)
            largest = max(largest, abs(d-value).max())
    for model in ('orca7', 'valence_hf'):
        opts = dict(proatoms=model, methods=METHODS, level=2, relaxed=True)
        a, b = ep.analyze(td, **opts), ep.analyze(gpu, **opts)
        assert b['hirshfeld']['proatoms'] == model
        for method in METHODS:
            for key, value in a[method].items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_allclose(b[method][key], value, atol=5.e-8, rtol=1.e-8,
                                               err_msg=method+' '+key)
                    largest = max(largest, abs(value-b[method][key]).max())
    print(name, 'GPU', largest)
