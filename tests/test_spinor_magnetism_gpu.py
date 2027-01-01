"""CUDA magnetic tensors and continuum contributions."""
from dataclasses import fields

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from benchmarks import spinor_magnetism as bench
from electrolites import spinor_magnetism as sm


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('pair', [0, 1])
@pytest.mark.parametrize('label', ['H', 'H2+', 'HeH', 'H3', 'LiH'])
def test_components(device, label, pair):
    m = bench.molecule(label)
    args = dict(pair=pair, origin=(.2, .08, -.05), magnetization=4.7, light_speed=12.)
    x, y = (sm.one_electron(m, gpu=g, **args) for g in (False, True))
    assert x.atoms == y.atoms and x.zeta == y.zeta
    assert_allclose(x.separation, y.separation, rtol=1.e-9)
    for a, b in zip((x, x.electronic, x.negative), (y, y.electronic, y.negative), strict=True):
        for f in fields(sm.Tensors):
            t = getattr(b, f.name)
            assert isinstance(t, device.ndarray)
            assert_allclose(getattr(a, f.name), t.get(), atol=2.e-10, rtol=1.e-9)
        assert_allclose(a.isotropic_ppm, b.isotropic_ppm.get(), atol=1.e-6, rtol=1.e-9)


@pytest.mark.parametrize('z', [1, 20, 80])
def test_radial(device, z):
    r = bench.ion(z, n=18, low=-3, high=4, gpu=True)
    assert max(abs(r['radial_chi']), abs(r['radial_sigma'])) < 1.e-9
    assert max(r['chi_anisotropy'], r['sigma_anisotropy']) < 5.e-11


def test_empty(device):
    m = gto.M(atom='H .2 0 0', basis='sto-3g', spin=1, verbose=0)
    s = sm.one_electron(m, [], gpu=True)
    assert s.shielding.shape == (0, 3, 3)
    assert_allclose(s.magnetizability.get(), np.eye(3)*float(s.negative.isotropic), atol=1.e-12)
