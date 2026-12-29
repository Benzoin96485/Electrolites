"""Device transpose actions for the physical ground bra of RHF singlets."""
import numpy as np
from numpy.testing import assert_allclose

from electrolites import local_ee_pair as ee, local_eom_pair as pair
from electrolites import local_eom_pair_dyson as dy
from test_local_ee_pair_links_gpu import backend, solver, water

__all__ = ['backend', 'solver', 'water']


def test_same_and_independent_bra(backend, solver):
    ref = pair.from_dlpno(solver, missing='mp2')
    host = ee.Problem(ref, mode='projected')
    device = ee.Problem(ref, mode='projected', batch_mb=128., **backend)
    sp = host.local_space()
    opts = dict(properties='fixed_t_bra', tol=1e-9, check_full=True)
    x, y = (p.solve(sp, 2, **opts) for p in (host, device))
    phase = np.sign(np.sum(x.right*y.right, axis=1))
    assert_allclose(x.energies, y.energies, atol=1e-9, rtol=0.)
    if device.graph_info:
        assert device.graph_info.replays > 0 and not device.graph_info.fallback
    for full in (False, True):
        if full:
            bra = dy.solve_lambda(ref, host.full_space(), mode='projected', **backend,
                                  batch_mb=128.)
            a, b = host.absorption(x, bra=bra), device.absorption(y, bra=bra)
        else:
            a, b = x.absorption, y.absorption
        print(backend, full, 'lambda', np.max(abs(a.lam-b.lam)),
              'f', np.max(abs(a.f-b.f)))
        assert_allclose(a.lam, b.lam, atol=1e-9, rtol=0.)
        assert_allclose(a.bra.full_residual, b.bra.full_residual, atol=1e-9, rtol=0.)
        assert_allclose(a.r0, b.r0*phase, atol=1e-9, rtol=0.)
        for u, v in ((a.dm_0k, b.dm_0k), (a.dm_k0, b.dm_k0)):
            assert_allclose(u, v*phase[:, None, None], atol=1e-8, rtol=0.)
        assert_allclose(a.f, b.f, atol=1e-8, rtol=0.)
