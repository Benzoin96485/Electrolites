"""Device gradient and Hessian checks for resonant Raman spectroscopy."""
import json

import numpy as np
import pytest

import electrolites
from benchmarks.rraman import DATA, compare, inputs, run
from electrolites import rraman as rr

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

CASES = json.loads(DATA.read_text())['cases']


@pytest.mark.parametrize('name', ['h2o', 'nh2', 'root3', 'tdhf', 'h2o-pbe0'])
def test_resonant_backend(name):
    electrolites.enable('rraman')
    row = CASES[name]
    native = name not in ('h2o', 'root3')
    gpu = run(row, electronic=True, gpu=True, native=native)
    cpu = run(row, electronic=True, native=native)
    assert gpu['backend'] == 'gpu'
    assert compare(row, gpu)['profile'] < .0045
    np.testing.assert_allclose(gpu['gradient'], cpu['gradient'], atol=2e-6, rtol=0.)
    np.testing.assert_allclose(gpu['mode_frequency'], cpu['mode_frequency'], atol=.02, rtol=0.)
    np.testing.assert_allclose(gpu['e00'], cpu['e00'], atol=.2, rtol=0.)
    np.testing.assert_allclose(gpu['activity'], cpu['activity'], atol=3e-4*cpu['activity'].max(), rtol=0.)


def test_device_inputs_return_host_arrays():
    row = CASES['h2o']
    mol, h, mass = inputs(row)
    grad = cp.asarray([[.01, 0., .01], [0., .01, 0.], [-.01, -.01, -.01]])
    r = rr.vertical_gradient(mol, cp.asarray(h), .3, grad, cp.asarray([1., 0., 0.]),
                             mass=cp.asarray(mass), laser=cp.asarray([60000., 62000.]))
    assert isinstance(r['polarizability'], np.ndarray)
    assert r['activity'].shape == (2, 9)
    np.testing.assert_array_equal(r['gradient'], grad.get())
