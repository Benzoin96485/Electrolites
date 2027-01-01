"""Native GFN site response on CUDA with CPU control archives."""
import pytest

import test_gfn as common
from test_gfn_moist_fod_gpu import require_cuda
from test_gfn_point_charges import MIXED, VALID, check_blocks, mixed, verify


gfn = common.gfn


@pytest.mark.parametrize('key', VALID)
def test_controls(gfn, key):
    require_cuda()
    verify(key, 'cuda')


@pytest.mark.parametrize('key', MIXED)
def test_mixed(gfn, key):
    require_cuda()
    mixed(key, 'cuda')


def test_blocked(gfn, monkeypatch):
    require_cuda()
    check_blocks(monkeypatch, 'cuda')


@pytest.mark.parametrize('level', (1, 2))
def test_many_sites(gfn, level):
    import numpy as np
    from electrolites.gfn import PointCharges
    from benchmarks import gfn_point_charges as ref
    require_cuda()
    # Identical total charge split across 100,000 fixed sites. A
    # materialized site-site Hessian would require at least 80 GB.
    key, n = f'orca/gfn{level}', 50000
    base = ref.solve(key, 'cuda')
    pc = base.point_charges
    sites = PointCharges(np.repeat(pc.coords, n, axis=0), np.repeat(pc.charges/n, n))
    large = ref.solve(key, 'cuda', point_charges=sites)
    direction = np.array([.6, -.3])
    small = base.point_charge_response(charges=direction)
    result = large.point_charge_response(charges=np.repeat(direction/n, n))
    assert abs(large.e_tot-base.e_tot) < 1.e-11
    np.testing.assert_allclose(large.gradient(), base.gradient(), atol=1.e-11, rtol=0.)
    summed = large.point_charge_gradient().reshape(2, n, 3).sum(1)
    np.testing.assert_allclose(summed, base.point_charge_gradient(), atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(result.hessian, small.hessian, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(result.d_gradient, small.d_gradient, atol=1.e-11, rtol=0.)
