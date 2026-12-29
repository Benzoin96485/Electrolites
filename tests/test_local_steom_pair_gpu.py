"""A100 at fixed T with independently expanded CPU charged and neutral solves."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import local_eom as le, local_eom_pair as pair
from electrolites import local_steom as local, local_steom_pair as neutral
import test_local_eom_pair_gpu

# Reuse the module-scoped pytest fixtures.
mf = test_local_eom_pair_gpu.mf
solver = test_local_eom_pair_gpu.solver


@pytest.mark.parametrize('missing', ['zero', 'mp2'])
@pytest.mark.parametrize('cache', [False, True])
def test_neutral_device(solver, missing, cache):
    ref = pair.from_dlpno(solver, missing=missing)
    dense = le.back_transform(solver, missing=missing)
    opts = dict(active=(2, 2), min_singles=0., conv_tol=1e-9)
    model = neutral.prepare(ref, mode='projected', backend='gpu', cache=cache, tile=11, **opts)
    control = local.prepare(dense, **opts)
    for a, b in ((model.ip, control.ip), (model.ea, control.ea)):
        assert_allclose(a.charged.energies, b.steps[-1].energies, atol=1e-8, rtol=0.)
        assert_allclose(a.steps[-1].full_residual, b.steps[-1].full_residual, atol=1e-8, rtol=0.)
    x = np.random.default_rng(8921).normal(size=(3, *ref.singles.shape))
    for triplet in (False, True):
        for method in ('steom', 'ih-fsmr'):
            kw = dict(triplet=triplet, method=method)
            j = control.singles.singles_hamiltonian(**kw)
            for left in (False, True):
                y = model.matvec(x, left=left, **kw)
                z = x.reshape(len(x), -1) @ (j if left else j.T)
                diff = abs(y.reshape(z.shape)-z).max()
                print('device action', missing, cache, triplet, method, left, diff)
                assert diff < 1e-8
    assert model._device is not None and (model.cache_bytes > 0) == cache
    assert model._device.ov.__class__.__module__.startswith('cupy')
    r = model.solve(3, conv_tol=1e-9)
    s = control.solve(3)
    p = model.properties(r)
    q = control.properties(s)
    print('energy', abs(r.energies-s.energies).max(), 'oscillator', abs(p.oscillator-q.oscillator).max())
    assert_allclose(r.energies, s.energies, atol=1e-8, rtol=0.)
    assert_allclose(p.oscillator, q.oscillator, atol=1e-7, rtol=0.)
    assert_allclose(p.state_dipoles, q.state_dipoles, atol=1e-7, rtol=0.)
    model.clear_cache()
    assert model._device is None and model.cache_bytes == 0
