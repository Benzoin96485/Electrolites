"""CPU and GPU comparisons of signed spectra and electronic matrix elements."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.chiroptical import DATA, run
from electrolites import chiroptical

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

CASES = json.loads(DATA.read_text())['cases']


@pytest.mark.parametrize('name', ['per', 'mirror-ht', 'tdhf', 'dft', 'cpp', 'cpp-tdhf', 'cpp-ht', 'hsoh-ecdht'])
def test_device_moments(name):
    electrolites.enable('chiroptical')
    row = CASES[name]
    options = dict(native=name in ('per', 'cpp'), include_spin=name == 'cpp')
    backend = 'gpu' if name in ('mirror-ht', 'per', 'cpp', 'cpp-ht') else 'cpu'
    cpu = run(row, **options)
    gpu = run(row, gpu=True, spectral_backend=backend, **options)
    assert gpu['spectral_backend'] == backend
    assert gpu['backend'] == gpu['response']['response_backend'] == 'gpu'
    np.testing.assert_allclose(gpu['e00'], cpu['e00'], rtol=0., atol=.04)
    for key in ('cd', 'cpl', 'differential_rate', 'rotatory_strength'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=5e-5*np.max(abs(cpu[key])), rtol=0.)
    if row['triplet']:
        np.testing.assert_array_equal(cpu['soc_indices'], gpu['soc_indices'])
        ref = cpu['sublevel_cpl']
        np.testing.assert_allclose(gpu['sublevel_cpl'], ref, atol=5e-5*abs(ref).max(), rtol=0.)
    if row['ht_step']:
        np.testing.assert_array_equal(gpu['ht_roots'], cpu['ht_roots'])
        assert abs(gpu['ht_overlaps']).min() > .7


def test_device_inputs():
    r = chiroptical.spectrum(cp.array([950.]), cp.array([.2]), cp.array([21000., 21010., 21020.]),
                             cp.eye(3), -1j*cp.eye(3), grid=cp.linspace(19000., 22000., 260),
                             magnetic_derivative=1j*cp.eye(3)[:, None]*.02, backend='gpu')
    assert isinstance(r['cpl'], np.ndarray)
    assert r['differential_rate'] > 0. and r['cd'].max() > 0.
