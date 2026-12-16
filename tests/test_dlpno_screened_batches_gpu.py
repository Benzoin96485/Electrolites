"""A packed T0 source must allow sparse, changing and consuming seeds."""
import numpy as np
import pytest

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.adjoint import _names
from electrolites.dlpno.ref_rhf import RefDLPNO
from electrolites.dlpno.reference_cpu import rebind
from test_dlpno_triples_gpu_sources import raw_sources
from test_dlpno_triples_source_batch_gpu import multi_state


@pytest.mark.parametrize('mode', ['window', 'resident', 'shared', 'checkpoint', 'cache'])
def test_only_zero_t0_batches_are_skipped(monkeypatch, mode):
    from electrolites.dlpno.parallel_sources_gpu import SourcePool, prepare_task, source_window
    from electrolites.dlpno.resident_regions_gpu import RegionPlan, ResidentPool
    from electrolites.dlpno.resident_shared_store_gpu import SharedRegionPlan, SharedResidentPool

    class Owner:
        _release_transposes = False

    owner = Owner()
    checkpoint = mode in ('checkpoint', 'cache')
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS', str(int(checkpoint)))
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB', '0')
    monkeypatch.setenv('DLPNO_RESIDENT_COTANGENT_CACHE_MIB', '4' if mode == 'cache' else '0')
    monkeypatch.setenv('DLPNO_RESIDENT_GRAPH_CACHE_MIB', '16' if mode == 'cache' else '0')
    raw, _ = raw_sources()
    variables = {k: ad.Variable(v.copy()) for k, v in raw.items()}
    inputs = list(variables.values())
    state = multi_state(variables)
    oracle = rebind(RefDLPNO._triplet_t0, **_names)
    reference = ad.Linearization([oracle(state, t)[0] for t in range(4)], inputs)
    groups, devices = [(0, 1), (2, 3)], (0, 1)
    if mode == 'window':
        pool = SourcePool(devices)
    else:
        pool_cls, plan_cls = ((ResidentPool, RegionPlan) if mode == 'resident'
                              else (SharedResidentPool, SharedRegionPlan))
        pool = pool_cls(devices, budget_bytes=128 << 20)
    try:
        if mode == 'window':
            outputs, stats = source_window(state, groups, devices=devices, energy_only=True, pool=pool)
        else:
            prepared = [prepare_task(state, group, True, 64 << 20, True) for group in groups]
            plan = plan_cls(prepared, pool, owner=owner)
            outputs, stats = plan.bridge(), plan.statistics
        graph = ad.Linearization(outputs, inputs)
        # The first sweep leaves the second task untouched. Reuse it with
        # independent seeds, then consume both tasks with one inactive.
        for i, seeds in enumerate([(1., 0., 0., 0.), (0.,)*4, (0., 0., -.4, .7)]):
            owner._release_transposes = i == 2
            z = [np.array(x) for x in seeds]
            expected = reference(z)
            actual = graph(z, release_graph=owner._release_transposes)
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_allclose(a, b, rtol=1.e-10, atol=3.e-10)
        if mode == 'window':
            assert stats['zero_energy_batches_skipped'] == 4
        else:
            assert plan.closed
            workers = stats['last_reverse_workers']
            assert all(w['regions'] == 0 for w in workers)
            if checkpoint:
                assert sum(w['store']['zero_energy_batches_skipped'] for w in workers) == 4
                assert sum(w['store']['verified_replays'] + w['store']['verified_cached_regions']
                           for w in workers) == 2
                assert all(w['store']['retained_graphs'] == 0 for w in workers)
    finally:
        pool.close()
