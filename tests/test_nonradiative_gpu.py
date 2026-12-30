"""Electronic golden-rule calculations on the CPU and GPU."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.nonradiative import DATA, run
from electrolites import nonradiative as nr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

CASES = json.loads(DATA.read_text())['cases']


@pytest.mark.parametrize('name,native', [
    ('ic-window-h2o', False), ('ic-h2o-pbe0', True), ('ic-tddft', False),
    ('ic-lih-ah', True), ('ic-nh3-mixed', False), ('ht-tdhf', True),
    ('isc-s1', False), ('isc-cf2', True), ('risc-s2', False),
])
def test_electronic(name, native):
    electrolites.enable('nonradiative')
    row = CASES[name]
    cpu = run(row, native=native, measure='normalized')
    # Keep both electronic GPU + CPU integration cases in the matrix.
    backend = 'cpu' if name in ('ic-tddft', 'isc-cf2') else 'gpu'
    gpu = run(row, gpu=True, native=native, measure='normalized', spectral_backend=backend)
    assert gpu['spectral_backend'] == backend
    assert gpu['backend'] == gpu['response']['response_backend'] == 'gpu'
    np.testing.assert_allclose(gpu['rate'], cpu['rate'], rtol=5e-5)
    np.testing.assert_allclose(gpu['e00'], cpu['e00'], rtol=0., atol=.04)
    if row['process'] == 'ic':
        assert gpu['response_residual'] < 1e-8
        a, b = gpu['cartesian_nac'], cpu['cartesian_nac']
        assert min(abs(a-b).max(), abs(a+b).max()) < 1e-6
    else:
        ref = cpu['sublevel_rates']
        np.testing.assert_allclose(gpu['sublevel_rates'], ref, atol=5e-5*ref.max(), rtol=0.)
        if row['ht_step']:
            np.testing.assert_array_equal(gpu['ht_roots'], cpu['ht_roots'])
            assert abs(gpu['ht_overlaps']).min() > .98


def test_device_inputs():
    options = dict(frequency=cp.array([600.]), displacement=cp.array([.2]), e00=cp.asarray(-150.),
                   backend='gpu')
    r = nr.isc(**options, soc=cp.asarray([1., 2j, 3.]), initial='triplet',
               soc_derivative=cp.ones((3, 1)), populations=cp.ones(3))
    assert isinstance(r['sublevel_rates'], np.ndarray)
    assert r['rate'] > 0. and nr.ic(**options, nac=cp.asarray([.005]))['rate'] > 0.
