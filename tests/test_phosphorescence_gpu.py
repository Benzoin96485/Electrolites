"""Compare restricted SOC triplet emission on the CPU and GPU."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.phosphorescence import DATA, run
from electrolites import phosphorescence as ph

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

CASES = json.loads(DATA.read_text())['cases']


@pytest.mark.parametrize('name', ['water-ht', 'tdhf-ht', 't2', 'cf2', 'h2o-pbe0', 'tddft'])
def test_triplet_emission(name):
    electrolites.enable('phosphorescence')
    row = CASES[name]
    options = dict(electronic=True, native=name in ('cf2', 'h2o-pbe0'), resolve_splitting=True)
    cpu = run(row, **options)
    backend = 'gpu' if name in ('water-ht', 'tdhf-ht', 'cf2') else 'cpu'
    gpu = run(row, gpu=True, spectral_backend=backend, **options)
    assert gpu['spectral_backend'] == backend
    assert gpu['backend'] == 'gpu'
    assert gpu['soc'].metadata['response_backend'] == 'gpu'
    np.testing.assert_array_equal(gpu['soc_indices'], cpu['soc_indices'])
    np.testing.assert_allclose(gpu['e00'], cpu['e00'], rtol=0., atol=.04)
    np.testing.assert_allclose(gpu['populations'], cpu['populations'], atol=2e-6)
    np.testing.assert_allclose(gpu['radiative_rate'], cpu['radiative_rate'], rtol=5e-5)
    for key in ('sublevel_rates', 'sublevel_phosphorescence'):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-4*cpu[key].max(), rtol=0.)
    if name.endswith('-ht'):
        np.testing.assert_array_equal(gpu['ht_soc_indices'], cpu['ht_soc_indices'])
        assert gpu['ht_soc_overlaps'].min() > .99
        np.testing.assert_allclose(gpu['phosphorescence_ht'], cpu['phosphorescence_ht'],
                                   atol=1e-4*cpu['phosphorescence'].max(), rtol=0.)


def test_device_moments():
    mu = cp.eye(3)*1j
    r = ph.spectrum(cp.asarray([500.]), cp.asarray([-.4]), cp.asarray([21000., 21001., 21002.]), mu,
                    grid=cp.linspace(18000., 22000., 250), dipole_derivative=mu[:, None]*.05, backend='gpu')
    assert isinstance(r['sublevel_rates'], np.ndarray)
    np.testing.assert_array_equal(r['transition_dipole'], mu.get())
    assert r['radiative_rate'] > 0.
