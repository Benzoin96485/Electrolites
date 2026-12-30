"""Exercise the electronic GPU path, including displaced transition densities."""
import numpy as np
import pytest

import electrolites
from benchmarks.vibronic import cases, compare, run
from electrolites import vibronic

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

CASES = cases()


@pytest.mark.parametrize('name', ['h2o-ht', 'nh2', 'root3', 'tdhf', 'h2o-pbe0'])
def test_vibronic_backend(name):
    electrolites.enable('vibronic')
    row = CASES[name]
    native = name not in ('h2o-ht', 'root3')
    cpu = run(row, electronic=True, native=native)
    backend = 'gpu' if name in ('h2o-ht', 'nh2', 'h2o-pbe0') else 'cpu'
    gpu = run(row, electronic=True, gpu=True, native=native, spectral_backend=backend)
    assert all(r['spectral_backend'] == backend for r in gpu.values())
    assert gpu['fluorescence']['backend'] == 'gpu'
    metrics = compare(row, gpu)
    assert max(metrics[k] for k in ('rate', 'absorption', 'fluorescence')) < .007
    for key, ref in cpu.items():
        result = gpu[key]
        np.testing.assert_allclose(result['e00'], ref['e00'], atol=.2, rtol=0.)
        np.testing.assert_allclose(result[key], ref[key], atol=4e-4*ref[key].max(), rtol=0.)
        np.testing.assert_allclose(result['radiative_rate'], ref['radiative_rate'], rtol=5e-5)
        if 'ht_roots' in ref:
            np.testing.assert_array_equal(result['ht_roots'], ref['ht_roots'])
            assert abs(result['ht_overlaps']).min() > .99
            np.testing.assert_allclose(result[key+'_ht'], ref[key+'_ht'], atol=4e-4*ref[key].max(), rtol=0.)


def test_device_inputs_return_host_spectra():
    result = vibronic.spectrum(cp.asarray([1600.]), cp.asarray([.35]), 16000., cp.ones(3),
                               grid=cp.linspace(10000., 24000., 100),
                               dipole_derivative=cp.ones((1, 3))*.05, backend='gpu')
    assert isinstance(result['fluorescence'], np.ndarray)
    assert result['radiative_rate'] > 0.
