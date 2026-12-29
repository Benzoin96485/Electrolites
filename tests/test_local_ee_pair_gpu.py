"""Device RHF EE Jacobians in pair coordinates, with host reference checks."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import eom_rccsd
import pytest

from electrolites import local_eom as le, local_eom_pair as pair, local_ee_pair as ee
import test_local_eom_pair_gpu

# Reuse the module-scoped pytest fixtures.
mf = test_local_eom_pair_gpu.mf
solver = test_local_eom_pair_gpu.solver


@pytest.mark.parametrize('triplet', [False, True])
@pytest.mark.parametrize('missing', ['zero', 'mp2'])
def test_device(solver, missing, triplet):
    ref = pair.from_dlpno(solver, missing=missing)
    dense = le.back_transform(solver, missing=missing)
    eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(dense.cc)
    h = eom.make_imds()
    host = ee.Problem(ref, triplet=triplet, tile=8)
    device = ee.Problem(ref, triplet=triplet, mode='projected', backend='gpu', tile=13)
    space = host.local_space()
    x, y = np.random.default_rng(3542).normal(size=(2, 3, space.size))
    result = device.action(space, x)
    adjoint = device.action(space, y, left=True)
    canonical = space.compress(np.stack([eom.matvec(t, h) for t in space.expand(x)]))
    print('EE', triplet, missing, 'degrees', space.size,
          'forward', np.max(abs(result-canonical)),
          'transpose', np.max(abs(y @ result.T-adjoint @ x.T)))
    assert_allclose(result, canonical, atol=1e-10, rtol=0.)
    assert_allclose(adjoint, host.action(space, y, left=True), atol=1e-10, rtol=0.)
    assert_allclose(y @ result.T, adjoint @ x.T, atol=1e-9, rtol=0.)
    assert device._op.h.ov.__class__.__module__.startswith('cupy')
    assert device.cache_bytes > 0
    opts = dict(left=True, tol=1e-8, properties=False if triplet else 'fixed_t')
    cpu = ee.Problem(ref, triplet=triplet, mode='projected')
    r, s = (p.solve(space, 2, **opts) for p in (device, cpu))
    print('EE energy', np.max(abs(r.energies-s.energies)), 'residual', r.projected_residual)
    assert_allclose(r.energies, s.energies, atol=1e-8, rtol=0.)
    assert_allclose(r.singles_weight, s.singles_weight, atol=1e-7, rtol=0.)
    if not triplet:
        print('EE f', np.max(abs(r.absorption.f-s.absorption.f)))
        assert_allclose(r.absorption.f, s.absorption.f, atol=1e-7, rtol=0.)
        assert_allclose(r.absorption.lam, s.absorption.lam, atol=1e-8, rtol=0.)
    device.clear_cache()
    assert device.cache_bytes == 0


@pytest.mark.parametrize('triplet', [False, True])
def test_device_adaptive(solver, triplet):
    """Compare both trajectories and their independently assessed tails."""
    ref = pair.from_dlpno(solver, missing='zero')
    options = dict(nroots=2, target=.001, add=2, max_steps=2,
                   coverage=.85, weight='amplitude', tol=1e-8)
    paths = []
    for backend in ('cpu', 'gpu'):
        p = ee.Problem(ref, triplet=triplet, mode='projected', backend=backend)
        paths.append(p.refine(p.local_space(), **options))
    cpu, gpu = paths
    assert len(cpu.steps) == len(gpu.steps) > 1
    for a, b in zip(cpu.steps, gpu.steps):
        np.testing.assert_array_equal(a.space.domains.ranks, b.space.domains.ranks)
        assert_allclose(a.energies, b.energies, atol=1e-8, rtol=0.)
        assert_allclose(a.full_residual, b.full_residual, atol=1e-8, rtol=0.)
        assert_allclose(a.external.shift, b.external.shift, atol=1e-8, rtol=0.)
        print('EE adaptive', triplet, b.space.size, 'energy', np.max(abs(a.energies-b.energies)),
              'shift', np.max(abs(a.external.shift-b.external.shift)),
              'residual', np.max(abs(a.full_residual-b.full_residual)))
    for a, b in zip(cpu.matches, gpu.matches):
        np.testing.assert_array_equal(a.order, b.order)
        assert_allclose(a.scores, b.scores, atol=1e-8, rtol=0.)
