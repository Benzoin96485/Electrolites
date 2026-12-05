import numpy as np
from electrolites.dlpno import reverse as ad
import json
import pytest
from electrolites.dlpno import resident_shared_store_gpu as shared

@pytest.mark.parametrize('kind',['pno','triples','triples_energy'])
def test_cached_complete_response(kind,monkeypatch,capsys):
    from test_dlpno_resident_shared_store_gpu import test_complete_resident_regions
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS','1')
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB','0')
    monkeypatch.setenv('DLPNO_ASYNC_SOURCE_REVERSE','0')
    reports=[]
    try:
        for mib in (0,4):
            monkeypatch.setenv('DLPNO_RESIDENT_READ_CACHE_MIB',str(mib))
            test_complete_resident_regions(kind,(0,1),'process',True)
            lines=capsys.readouterr().out.splitlines()
            report=json.loads(next(x.split(' ',1)[1] for x in lines if x.startswith('SHARED_RESIDENT_REPORT ')))
            reports.append(report)
        before=reports[0]['statistics']['last_reverse_workers']
        after=reports[1]['statistics']['last_reverse_workers']
        old=sum(x['store']['read_materializations'] for x in before)
        new=sum(x['store']['read_materializations'] for x in after)
        assert new<old,(old,new)
        assert all(x['store']['device_read_cache_bytes']<=4<<20 for x in after)
        print('READ_CACHE_REPORT '+json.dumps(dict(kind=kind,uncached_materializations=old,cached_materializations=new,reports=reports)))
    finally:shared.close_pools()

def test_drift_still_rejected(monkeypatch):
    from test_dlpno_resident_checkpoint_gpu import test_replay_drift_fails_and_releases
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS','1')
    monkeypatch.setenv('DLPNO_RESIDENT_READ_CACHE_MIB','4')
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB','0')
    try:test_replay_drift_fails_and_releases()
    finally:shared.close_pools()

@pytest.mark.parametrize('cache_mib',[0,1])
def test_cached_immutable_inputs_and_consumed_sibling(monkeypatch,cache_mib):
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS','1')
    monkeypatch.setenv('DLPNO_RESIDENT_READ_CACHE_MIB','4')
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB',str(cache_mib))
    from test_dlpno_resident_shared_store_gpu import pno_data,pno_state,pno_oracle,defer_sources,Owner
    from electrolites.dlpno.resident_regions_gpu import prepare_pno
    from electrolites.dlpno.deferred_reads import capture_reads
    raw,rng=pno_data();variables={k:ad.Variable(v.copy()) for k,v in raw.items()};inputs=list(variables.values())
    state=pno_state(variables);defer_sources(state)
    with capture_reads():prepared=[prepare_pno(state,g) for g in [(0,1),(2,4),(5,8)]]
    expected=pno_oracle(variables);seeds=[rng.normal(size=x.shape) for x in expected]
    gold=ad.Linearization(expected,inputs)(seeds)
    first_owner=Owner();second_owner=Owner();first_owner._release_transposes=second_owner._release_transposes=True
    pool=shared.SharedResidentPool((0,),budget_bytes=64<<20)
    try:
        first=shared.SharedRegionPlan(prepared,pool,owner=first_owner);out1=first.bridge()
        second=shared.SharedRegionPlan(prepared,pool,owner=second_owner);out2=second.bridge()
        assert second.statistics['uploaded_input_bytes']==0
        assert all(x['live_bytes']<=(cache_mib+4)<<20 for x in second.statistics['workers'])
        # Each worker holds the original immutable primal snapshot.
        variables['M'].v.flat[0]+=.25
        bars1=ad.Linearization(out1,inputs)(seeds)
        assert first.closed and not second.closed
        bars2=ad.Linearization(out2,inputs)([.37*x for x in seeds])
        assert max(np.max(abs(a-b),initial=0.) for a,b in zip(bars1,gold))<2e-9
        assert max(np.max(abs(a-.37*b),initial=0.) for a,b in zip(bars2,gold))<2e-9
        info=second.statistics['last_reverse_workers'][0]
        assert info['live_bytes']<=(cache_mib+4)<<20 and info['store']['verified_replays']==6
        assert info['regions']==0 and info['store']['device_input_cache_bytes']<=(cache_mib+4)<<20
        if not cache_mib:assert info['store']['input_evictions']>0
    finally:cleanup=pool.close()
    assert all(x['live_bytes']==x['reserved_bytes']==0 and x['store']['host_input_bytes']==0 for x in cleanup)

