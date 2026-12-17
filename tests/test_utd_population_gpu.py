"""Unrestricted TD orbital response on native and transferred roots."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.utd_population import DATA, molecule, solve
from electrolites import excited_population as ep
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['nh2-uhf-rpa', 'ch2-fc-tda', 'nh2-pbe-rpa',
                                  'ch2-pbe0-tda', 'nh2-cam-tda', 'ch2-tpss-rpa'])
def test_gpu_relaxation(name):
    electrolites.enable('excited_population')
    with np.load(DATA) as data:
        ref = json.loads(str(data['cases']))[name]
    mol, state = molecule(ref['input']), ref['state']
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    cpu = solve(name, mol, level=1)
    gpu = solve(name, mol, level=1, gpu=True)
    a = ep.densities(cpu, state, relaxed=True)
    b = ep.densities(gpu, state, relaxed=True)
    assert b['backend'] == 'gpu' and b['orbital_residual'] < 1e-8 and b['root_residual'] < 1e-6
    for key in ('relaxed', 'orbital_response'):
        assert isinstance(b[key], cp.ndarray)
        np.testing.assert_allclose(host(b[key]), a[key], rtol=0, atol=2e-6)
    p, q = [ep.analyze(td, state, methods=methods, level=1, block_size=2048, relaxed=True)
            for td in (cpu, gpu)]
    for m in methods:
        for key in ('charges', 'spin', 'delta_spin', 'orbital_response_charges',
                    'orbital_response_spin'):
            np.testing.assert_allclose(q[m][key], p[m][key], rtol=0, atol=5e-7)
