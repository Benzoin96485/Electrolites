"""Host and A100 checks of shared spin-resolved Lambda corrections."""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks.local_ueom_pair_response import OPTIONS, SELECT, _roots
from electrolites import local_ueom_pair_dyson as dy
from electrolites import local_ueom_pair_response as response
from test_local_ee_pair_links_gpu import backend
from test_local_ueom_pair_gpu import mf, refs, solver

__all__ = ['backend', 'mf', 'refs', 'solver']


def test_joint_response(backend, refs):
    ref, _ = refs
    roots = _roots(ref)
    a, b = [response.solve(ref, *roots, batch_mb=128., **OPTIONS, **opt)
            for opt in ({}, backend)]
    for key in ('full_residual', 'minimum_gap', 'induced_lambda', 'pair_norms',
                'external_dual_norm', 'induced_dual_norm', 'pair_residual', 'pair_gaps'):
        assert_allclose(getattr(a, key), getattr(b, key), atol=1e-9, rtol=0.)
    assert_allclose(a.bra.lam, b.bra.lam, atol=1e-9, rtol=0.)
    assert_array_equal(a.strong, b.strong)
    assert not np.all(a.strong)
    assert a.response_residual < 1e-10 and b.response_residual < 1e-10
    assert a.cache_bytes > 0 and b.cache_bytes > 0
    err = []
    for x, y in zip(a.shifts[:-1], b.shifts[:-1]):
        for name in ('induced_mo', 'external_mo'):
            assert_allclose(getattr(x, name), getattr(y, name), atol=1e-9, rtol=0.)
        for name in ('ground_ao', 'ground_mo', 'charged_mo', 'residue', 'pole_strength'):
            assert_allclose(getattr(x.corrected, name), getattr(y.corrected, name),
                            atol=1e-9, rtol=0.)
        err.append(np.max(abs(x.residue_shift-y.residue_shift)))
    for step in ('original', 'external', 'corrected'):
        x, y = [getattr(r.shifts[-1], step) for r in (a, b)]
        for key in ('f', 'mu_0k', 'mu_k0', 'dm_0k', 'dm_k0'):
            assert_allclose(getattr(x, key), getattr(y, key), atol=1e-9, rtol=0.)
    print(ref.missing, backend['backend'], 'Lambda', np.max(abs(a.bra.lam-b.bra.lam)),
          'response', np.max(abs(a.induced_lambda-b.induced_lambda)), 'residue', max(err),
          'f', np.max(abs(x.f-y.f)))


def test_warm_steps(backend, solver):
    from electrolites.local_ueom_pair import from_dlpno
    ref = from_dlpno(solver)
    a, b = [dy.refine_lambda(ref, batch_mb=128., weight='amplitude', max_steps=3,
                             warm_start=True, **SELECT, **OPTIONS, **opt)
            for opt in ({}, backend)]
    for x, y in zip(a.steps, b.steps, strict=True):
        assert x.space.size == y.space.size
        assert_allclose(x.lam, x.space.project(y.space, y.lam), atol=1e-9, rtol=0.)
        assert_allclose(x.full_residual, y.full_residual, atol=1e-9, rtol=0.)
        assert_allclose(x.external_norm, y.external_norm, atol=1e-9, rtol=0.)
        print(backend['backend'], x.space.size, 'residual', abs(x.full_residual-y.full_residual))
