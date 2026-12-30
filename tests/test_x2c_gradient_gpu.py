"""Compare analytic projected gradients and all five terms on CPU and CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import x2c_coulomb as ref
from benchmarks import x2c_gradient as grad
from electrolites import x2c_coulomb as pc


@pytest.fixture(scope='module', autouse=True)
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')


@pytest.mark.parametrize('label', ['cluster', 'lih', 'water'])
def test_gpu_gradient(label):
    mol = grad.system(label)
    opts = dict(field=ref.DIRECTION*.005, origin=ref.ORIGIN,
                conv_tol=1.e-12, conv_tol_grad=3.e-9, uncontract=label != 'water')
    a = pc.solve(mol, **opts)
    b = pc.solve(mol, gpu=True, block_size=2, **opts)
    x = a.gradient(components=True)
    y = b.gradient(components=True)
    assert_allclose(x.total, y.total, atol=5.e-8, rtol=0.)
    assert_allclose(y.total.sum(axis=0), -opts['field']*mol.charge, atol=2.e-11)
    for key in ('one', 'interaction', 'projection', 'pulay', 'nuclear'):
        assert_allclose(getattr(y, key), getattr(x, key), atol=3.e-7, rtol=1.e-7)
    assert_allclose(b.gradient([1]), y.total[[1]], atol=1.e-13, rtol=1.e-13)


def test_four_component_split():
    split = grad.split(ref.cluster(), gpu=True)
    assert max(split['projection_error'], split['explicit_error']) < 5.e-9


def test_device_field_gradient():
    row = grad.check('cluster', gpu=True, field=True, directional=True)
    assert np.max(row['error']) < 4.e-8
