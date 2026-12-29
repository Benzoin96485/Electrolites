"""EA device caches against CPU direct strips with no setup retained."""
import pytest

from electrolites import local_eom_pair as pair, local_ueom_pair as upair
from test_local_eom_ea_cache import _frames, _check
from test_local_eom_gpu import mf
from test_local_eom_pair_gpu import solver as rhf_solver
from test_local_ueom_pair_gpu import solver as uhf_solver

# Pytest discovers imported fixtures on this module.
__all__ = ['mf', 'rhf_solver', 'uhf_solver']


def test_shared_rhf_on_device(rhf_solver):
    ref = pair.from_dlpno(rhf_solver, missing='mp2')
    sp = _frames(ref.full_space('EA'), ('high',))

    def make(mode):
        return pair.Problem(ref, 'EA', mode='projected', backend='gpu', ea_cache=mode, tile=5)

    _check(make, pair.Problem(ref, 'EA'), sp, len(sp.blocks), backend='gpu')


def test_device_link_workspace_retry(rhf_solver, monkeypatch):
    import cupy as cp
    import numpy as np
    from electrolites import _local_eom_ea_links as links

    ref = pair.from_dlpno(rhf_solver)
    sp = _frames(ref.full_space('EA'), ('high',))
    p = pair.Problem(ref, 'EA', mode='projected', backend='gpu').prepare(sp)
    p.release_intermediates()
    x = np.random.default_rng(42).normal(size=(3, sp.size))
    expected = [p.action(sp, x, left=left) for left in (False, True)]
    attempted = []
    product = links._product

    def reject_large(panels, cols, terms, *args):
        if terms[0].shape[:2] != (1, 1):
            attempted.append(terms[0].shape[:2])
            raise cp.cuda.memory.OutOfMemoryError(1024, 1024, 1024)
        return product(panels, cols, terms, *args)

    monkeypatch.setattr(links, '_product', reject_large)
    for left, answer in enumerate(expected):
        np.testing.assert_allclose(p.action(sp, x, left=left), answer, atol=1e-12, rtol=0.)
    assert attempted and p._h is None


def test_resident_retry_and_exhaustion(rhf_solver, monkeypatch):
    import cupy as cp
    import numpy as np
    from electrolites import _local_eom_ri_action as action

    ref = pair.from_dlpno(rhf_solver)
    sp = _frames(ref.full_space('EA'), ('medium',))
    p = pair.Problem(ref, 'EA', mode='projected', backend='gpu')
    control = pair.Problem(ref, 'EA', mode='projected', ea_cache='compact')
    x = np.random.default_rng(49).normal(size=sp.size)
    transfer = action._device
    attempts = []

    def fail_once(data, xp, cache=None):
        if cache is None and xp is cp:
            attempts.append(1)
            if len(attempts) != 2:
                raise cp.cuda.memory.OutOfMemoryError(1024, 1024, 1024)
        return transfer(data, xp, cache)

    monkeypatch.setattr(action, '_device', fail_once)
    with pytest.warns(RuntimeWarning, match='compact'):
        p.prepare(sp)
    assert len(attempts) == 2 and p.ea_cache_info.policy == 'compact'
    np.testing.assert_allclose(p.action(sp, x), control.action(sp, x), atol=1.e-12, rtol=0.)
    assert p.action_bytes == control.action_bytes
    with pytest.warns(RuntimeWarning, match='compact'):
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            p.prepare(ref.full_space('EA'))
    assert len(attempts) == 4 and p.ea_cache_info is None and p.action_bytes == 0
    explicit = pair.Problem(ref, 'EA', mode='projected', backend='gpu', ea_cache='local')
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        explicit.prepare(sp)
    assert len(attempts) == 5


@pytest.mark.parametrize('spin', ('alpha', 'beta'))
@pytest.mark.parametrize('pattern', (('high', 'high'), ('low', 'high'), ('high', 'low')))
def test_rectangular_and_wedge_on_device(uhf_solver, spin, pattern):
    ref = upair.from_dlpno(uhf_solver, missing='mp2')
    sp = _frames(ref.full_space(spin, sector='EA'), pattern)
    s = int(spin == 'beta')
    selected = ((sum(sp.nocc) if pattern[0] == 'high' else 0)
                + (sp.nocc[1-s] if pattern[1] == 'high' else 0))

    def make(mode):
        return upair.Problem(ref, 'EA', mode='projected', backend='gpu', ea_cache=mode, tile=9)

    _check(make, upair.Problem(ref, 'EA'), sp, selected, backend='gpu')
