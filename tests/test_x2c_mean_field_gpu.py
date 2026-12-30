"""Device-resident molecular Fock decoupling and stationary gradients."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import x2c_coulomb as ref
from benchmarks import x2c_gradient as grad
from benchmarks import x2c_mean_field as bench
from electrolites import x2c_mean_field as mm


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('label', ['lih', 'cluster', 'water', 'oh'])
def test_response_device(device, label):
    m = grad.system(label)
    kw = dict(field=.01*ref.DIRECTION, origin=ref.ORIGIN, conv_tol_grad=2.e-9)
    a = mm.solve(m, **kw)
    b = mm.solve(m, gpu=True, **kw)
    assert b.backend == 'gpu' and b.residual < 2.e-9
    for name in ('density', 'fock', 'hcore', 'small', 'large', 'mo_coeff', 'mo_occ',
                 'mo_energy', 'negative_energy', 'rkb_density'):
        assert isinstance(getattr(b, name), device.ndarray)
    for key in ('e_tot', 'e_one', 'e_two', 'gap'):
        assert_allclose(getattr(a, key), getattr(b, key), atol=1.e-7, rtol=1.e-10)
    assert_allclose(a.dipole(), b.dipole(), atol=1.e-7, rtol=0.)
    assert_allclose(a.gradient(), b.gradient(), atol=5.e-8, rtol=0.)
    assert_allclose(b.gradient().sum(axis=0), -kw['field']*m.charge, atol=1.e-10)
    assert_allclose(b.density.get(), a.density, atol=5.e-7, rtol=2.e-6)
    for key in ('rho0', 'V'):
        assert_allclose(b.efg([0])[0][key], a.efg([0])[0][key], atol=1.e-6, rtol=1.e-8)
    if m.spin:
        assert_allclose(b.hfc([0])[0]['A'], a.hfc([0])[0]['A'], atol=5.e-5, rtol=5.e-7)
    c = mm.solve(m, gpu=True, dm0=b.density if m.spin else b.density.sum(axis=0), **kw)
    assert_allclose(c.e_tot, b.e_tot, atol=2.e-10, rtol=0.)


def test_dense_device(device):
    row = bench.dense_probe(ref.cluster(), gpu=True)
    assert row['energy_error'] < 1.e-11
    assert max(row['density_error'], row['eps_error']) < 5.e-8
    assert max(row['electric_error'], row['spin_error']) < 3.e-8
    assert max(row['j'], row['k']) < 1.e-12


def test_high_charge_device(device):
    report = bench.atom('Xe', 52, 0, finite=True, gpu=True)
    assert report['error'] < 1.e-9 and np.isfinite(report['gap'])


def test_degenerate_pi_with_common_orbitals(device):
    # The field-free real pi pair admits an arbitrary rotation about OH.
    # Prepare both backends in the same self-consistent orientation.
    mol = grad.system('oh')
    a = mm.solve(mol, conv_tol=1.e-12, conv_tol_grad=2.e-9)
    b = mm.solve(mol, dm0=a.density, gpu=True, conv_tol=1.e-12, conv_tol_grad=2.e-9)
    assert_allclose(a.hfc([0])[0]['A'], b.hfc([0])[0]['A'], atol=5.e-5, rtol=1.e-7)
    assert_allclose(a.rkb_density, b.rkb_density.get(), atol=5.e-8, rtol=0.)
