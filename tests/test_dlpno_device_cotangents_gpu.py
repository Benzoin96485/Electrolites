"""Bounded device source bars, independent CPU derivatives and exact failures."""
import json
import numpy as np
import cupy as cp
import pytest
from electrolites.dlpno import reverse as ad
from electrolites.dlpno import resident_shared_store_gpu as shared
from electrolites.dlpno.device_cotangents_gpu import DeviceCotangents


@pytest.fixture(autouse=True)
def cache_path(monkeypatch):
    monkeypatch.setenv('DLPNO_RESIDENT_COTANGENT_CACHE_MIB','1')
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS','1')
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB','0')
    monkeypatch.setenv('DLPNO_ASYNC_SOURCE_REVERSE','0')
    yield
    shared.close_pools()


def stats():
    return dict(reverse_host_bytes=0, reverse_transfers=0)


@pytest.mark.parametrize('limit',[64,256,16384])
def test_bounded_accumulation_against_independent_host(limit):
    rng=np.random.default_rng(4617)
    statistics=stats();cache=DeviceCotangents(limit,statistics);gold={}
    for row in range(12):
        for key,n in [(5,13),(1,3),(9,31),(2,11),(1,3)]:
            value=rng.normal(size=(n,))
            if key in gold:gold[key]+=value
            else:gold[key]=value.copy()
            cache.add(key,cp.asarray(value))
            assert cache.live<=limit
    cache.flush()
    assert cache.live==0 and not cache.device
    for key in gold:np.testing.assert_allclose(cache.host[key],gold[key],rtol=1e-13,atol=1e-13)
    if limit==16384:
        assert statistics['device_cotangent_hits']>0
        assert statistics['reverse_transfers']==1
        assert statistics['reverse_host_bytes']==sum(x.nbytes for x in gold.values())
    if limit==64:assert statistics['device_cotangent_oversized_transfers']>0
    print('DEVICE_COTANGENT_BOUND '+json.dumps(dict(limit=limit,**statistics)))


def test_scalar_empty_arrays_and_result_lifetime():
    statistics=stats();cache=DeviceCotangents(128,statistics)
    cache.add(0,cp.array(2.,dtype=cp.float64));cache.add(0,cp.array(3.,dtype=cp.float64))
    cache.add(1,cp.empty((0,2),dtype=cp.float64));cache.flush()
    first=cache.host[0];assert first.shape==() and first==5.
    assert cache.host[1].shape==(0,2)
    cache.discard();del cache
    assert first==5.


def test_packing_oom_flushes_without_extra_device_storage(monkeypatch):
    statistics=stats();cache=DeviceCotangents(128,statistics)
    cache.add(0,cp.arange(4,dtype=cp.float64));cache.add(1,cp.ones(3,dtype=cp.float64))
    def fail(*args,**kwargs):raise cp.cuda.memory.OutOfMemoryError(64,128,128)
    with monkeypatch.context() as patch:
        patch.setattr(cp,'concatenate',fail);cache.flush()
    np.testing.assert_array_equal(cache.host[0],np.arange(4))
    np.testing.assert_array_equal(cache.host[1],np.ones(3))
    assert cache.live==0 and statistics['device_cotangent_unpacked_flushes']==1


def test_fp64_and_explicit_limit():
    with pytest.raises(ValueError):DeviceCotangents(0,stats())
    cache=DeviceCotangents(128,stats())
    with pytest.raises(ValueError,match='FP64'):cache.add(0,cp.zeros(2,dtype=cp.float32))
    cache.add(0,cp.zeros(2,dtype=cp.float64))
    with pytest.raises(ValueError,match='shape'):cache.add(0,cp.zeros(3,dtype=cp.float64))
    cache.discard()


@pytest.mark.parametrize('kind',['pno','triples','triples_energy'])
@pytest.mark.parametrize('devices,executor',[((0,),'thread'),((0,1),'process')])
def test_complete_cached_sources_cpu_and_fd(kind,devices,executor):
    from test_dlpno_resident_shared_store_gpu import test_complete_resident_regions
    test_complete_resident_regions(kind,devices,executor,True)


@pytest.mark.parametrize('kind',['sc_mp2','pno','recompute','tno'])
def test_subspace_responses(monkeypatch,kind):
    from test_dlpno_resident_subspaces_gpu import test_shared_subspace_complete_sources
    test_shared_subspace_complete_sources(monkeypatch,kind,'0,1','process',16,kind in ('pno','recompute'),kind=='tno')


@pytest.mark.parametrize('cache_mib',[0,1])
def test_inputs_and_consumed_sibling(monkeypatch,cache_mib):
    from test_dlpno_resident_checkpoint_gpu import test_immutable_inputs_and_consumed_sibling
    test_immutable_inputs_and_consumed_sibling(monkeypatch,cache_mib)


def test_forward_drift_not_accepted():
    from test_dlpno_resident_checkpoint_gpu import test_replay_drift_fails_and_releases
    test_replay_drift_fails_and_releases()


@pytest.mark.parametrize('failure',['memory','logic'])
def test_exact_replay_after_memory_failure_only(monkeypatch,failure):
    from test_dlpno_resident_shared_store_gpu import pno_data,pno_state,pno_oracle,defer_sources,Owner
    from electrolites.dlpno.resident_regions_gpu import prepare_pno
    from electrolites.dlpno.deferred_reads import capture_reads
    from electrolites.dlpno.resident_checkpoint_store_gpu import CheckpointStore
    raw,rng=pno_data();variables={k:ad.Variable(v.copy()) for k,v in raw.items()};inputs=list(variables.values())
    state=pno_state(variables);defer_sources(state)
    with capture_reads():prepared=[prepare_pno(state,g) for g in [(0,1),(2,4),(5,8)]]
    expected=pno_oracle(variables);seeds=[rng.normal(size=x.shape) for x in expected]
    gold=ad.Linearization(expected,inputs)(seeds)
    owner=Owner();owner._release_transposes=True
    pool=shared.SharedResidentPool((0,),budget_bytes=64<<20)
    try:
        plan=shared.SharedRegionPlan(prepared,pool,owner=owner);outputs=plan.bridge()
        original=CheckpointStore._region_cotangents;attempts=[]
        def injected(self,key,seed,needed):
            attempts.append(key)
            if len(attempts)==2:
                assert self.statistics['device_cotangent_live_bytes']>0
                if failure=='memory':raise cp.cuda.memory.OutOfMemoryError(512,1024,1024)
                raise RuntimeError('intentional nonmemory failure')
            return original(self,key,seed,needed)
        with monkeypatch.context() as patch:
            patch.setattr(CheckpointStore,'_region_cotangents',injected)
            if failure=='logic':
                with pytest.raises(RuntimeError,match='intentional nonmemory'):
                    ad.Linearization(outputs,inputs)(seeds)
                assert len(attempts)==2
            else:
                bars=ad.Linearization(outputs,inputs)(seeds)
                error=max(np.max(abs(a-b),initial=0.) for a,b in zip(bars,gold))
                assert error<2e-9
                assert len(attempts)==4 and attempts[1]==attempts[2]
                report=plan.statistics['last_reverse_workers'][0]['store']
                assert report['device_cotangent_memory_retries']==1
                assert report['device_cotangent_live_bytes']==0
                assert plan.closed
                print('DEVICE_COTANGENT_RECOVERY '+json.dumps(dict(error=float(error),statistics=report)))
    finally:cleanup=pool.close()
    assert all(x['live_bytes']==x['reserved_bytes']==0 for x in cleanup)


def test_async_parent_dependencies(monkeypatch):
    from test_dlpno_async_reverse import test_shared_parent_two_stages_and_primary_thread
    test_shared_parent_two_stages_and_primary_thread(monkeypatch)


def test_ccsd_metric_and_coefficient_response(monkeypatch):
    from test_dlpno_ccsd_shared_overlap_gpu import test_packed_complete_overlap_sources
    test_packed_complete_overlap_sources(monkeypatch,'0,1',True)


def test_t1_metric_and_coefficient_response(monkeypatch):
    from test_dlpno_shared_t1_overlaps_gpu import test_shared_complete_sources
    test_shared_complete_sources((0,),(0,1),'process',True,0.,monkeypatch)


def test_mixed_cached_and_bounded_host_regions_preserve_source_order(monkeypatch):
    from test_dlpno_resident_shared_store_gpu import pno_data,pno_state,pno_oracle,defer_sources,Owner
    from electrolites.dlpno.resident_regions_gpu import prepare_pno
    from electrolites.dlpno.deferred_reads import capture_reads
    from electrolites.dlpno.resident_checkpoint_store_gpu import CheckpointStore
    monkeypatch.setenv('DLPNO_RESIDENT_COTANGENT_FAST_GUARD','0')
    raw,rng=pno_data();variables={k:ad.Variable(v.copy()) for k,v in raw.items()};inputs=list(variables.values())
    state=pno_state(variables);defer_sources(state)
    with capture_reads():prepared=[prepare_pno(state,g) for g in [(0,1),(2,4),(5,8)]]
    expected=pno_oracle(variables);seeds=[rng.normal(size=x.shape) for x in expected]
    gold=ad.Linearization(expected,inputs)(seeds)
    owner=Owner();owner._release_transposes=True
    pool=shared.SharedResidentPool((0,),budget_bytes=64<<20)
    seen=[]
    def middle_host(self,groups):
        seen.append(len(groups))
        if len(seen)==2:assert self.statistics['device_cotangent_live_bytes']>0
        return len(seen)==2
    try:
        plan=shared.SharedRegionPlan(prepared,pool,owner=owner);outputs=plan.bridge()
        with monkeypatch.context() as patch:
            patch.setattr(CheckpointStore,'_requires_chunking',middle_host)
            bars=ad.Linearization(outputs,inputs)(seeds)
        assert len(seen)==3
        error=max(np.max(abs(a-b),initial=0.) for a,b in zip(bars,gold));assert error<2e-9
        report=plan.statistics['last_reverse_workers'][0]['store']
        assert report['device_cotangent_host_regions']==1
        assert report['chunked_reverse_regions']==1
        assert report['device_cotangent_flushes']==2
        assert report['device_cotangent_live_bytes']==0 and plan.closed
    finally:cleanup=pool.close()
    assert all(x['live_bytes']==x['reserved_bytes']==0 for x in cleanup)


def test_partial_host_commit_failure_never_replays_region(monkeypatch):
    from test_dlpno_resident_shared_store_gpu import pno_data,pno_state,defer_sources,Owner
    from electrolites.dlpno.resident_regions_gpu import prepare_pno
    from electrolites.dlpno.deferred_reads import capture_reads
    from electrolites.dlpno.resident_checkpoint_store_gpu import CheckpointStore
    monkeypatch.setenv('DLPNO_RESIDENT_COTANGENT_FAST_GUARD','0')
    raw,rng=pno_data();variables={k:ad.Variable(v.copy()) for k,v in raw.items()};inputs=list(variables.values())
    state=pno_state(variables);defer_sources(state)
    with capture_reads():prepared=[prepare_pno(state,g) for g in [(0,1),(2,4),(5,8)]]
    owner=Owner();owner._release_transposes=True
    pool=shared.SharedResidentPool((0,),budget_bytes=64<<20)
    attempts=[];flushes=[]
    original_region=CheckpointStore._region_cotangents
    def record_region(self,key,seed,needed):
        attempts.append(key);return original_region(self,key,seed,needed)
    def middle_host(self,groups):return len(attempts)==2
    original_flush=DeviceCotangents.flush
    def partial_failure(self):
        if self.live:
            flushes.append(self.live)
            key=next(iter(self.device))
            self._host_add(key,cp.asnumpy(self.device[key]))
            raise cp.cuda.memory.OutOfMemoryError(512,1024,1024)
        return original_flush(self)
    try:
        plan=shared.SharedRegionPlan(prepared,pool,owner=owner);outputs=plan.bridge()
        seeds=[rng.normal(size=x.shape) for x in outputs]
        with monkeypatch.context() as patch:
            patch.setattr(CheckpointStore,'_region_cotangents',record_region)
            patch.setattr(CheckpointStore,'_requires_chunking',middle_host)
            patch.setattr(DeviceCotangents,'flush',partial_failure)
            with pytest.raises(cp.cuda.memory.OutOfMemoryError):
                ad.Linearization(outputs,inputs)(seeds)
        assert len(attempts)==2 and len(flushes)==1
    finally:cleanup=pool.close()
    assert all(x['live_bytes']==x['reserved_bytes']==0 for x in cleanup)
