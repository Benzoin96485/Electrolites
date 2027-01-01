"""Signed RKB transitions and energy sums on CUDA."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import spinor_spectrum as bench
from electrolites import spinor_spectrum as spec


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('quadrupole', [False, True])
@pytest.mark.parametrize('pair', [0, 1])
def test_response(device, cart, quadrupole, pair):
    mol = gto.M(atom='He .3 -.2 .1; H .71 .92 -.19', basis='6-31g**',
                charge=2, spin=1, cart=cart, verbose=0)
    args = dict(pair=pair, quadrupole=quadrupole, field=(.001, -.002, .003),
                qfield=(.001, 0., 0., 0., -.0003, 0.), light_speed=12.)
    cpu, gpu = (spec.one_electron(mol, gpu=d, **args) for d in (False, True))
    assert_allclose(cpu.energy, gpu.energy, atol=1.e-12)
    assert_allclose(cpu.multiplicity, gpu.multiplicity, atol=0.)
    for k in ('gap', 'moments', 'residue'):
        assert isinstance(getattr(gpu, k), device.ndarray)
        assert_allclose(getattr(cpu, k), getattr(gpu, k).get(), atol=3.e-8, rtol=1.e-8)
    for neg in (True, False):
        for freq, damping in [(0., 0.), ([.13, -.13], .007)]:
            a, b = [s.response(freq, damping=damping, negative=neg) for s in (cpu, gpu)]
            for k in ('matrix', 'velocity', 'velocity_static', 'dipole_current',
                      'modified_velocity', 'length_velocity'):
                assert isinstance(getattr(b, k), device.ndarray)
                assert_allclose(getattr(a, k), getattr(b, k).get(), atol=1.e-8, rtol=1.e-8)
        for key in (('dipole', 'velocity', 'quadrupole') if quadrupole else ('dipole', 'velocity')):
            for n in (-2, 0):
                assert_allclose(cpu.sum_rule(n, kind=key, negative=neg),
                                gpu.sum_rule(n, kind=key, negative=neg), atol=1.e-8, rtol=1.e-8)


@pytest.mark.parametrize('z,rank', [(1, 2), (40, 1), (80, 1)])
def test_angular_blocks(device, z, rank):
    row = bench.compare(z, n=24 if rank == 1 else 14, low=-2, high=5, rank=rank, gpu=True)
    assert abs(row['radial']) < 2.e-9*row['signed']
    assert abs(row['radial_positive']) < 2.e-9*row['electronic']
    assert row['parity_error'] < 1.e-6


def test_empty_space(device):
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    s = spec.one_electron(mol, gpu=True)
    x = s.response([0., .1], negative=False)
    assert_allclose(x.matrix.get(), np.zeros((2, 9, 9)), atol=0.)
    assert s.sum_rule(negative=False) == 0.
