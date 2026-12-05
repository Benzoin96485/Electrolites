import json
import pytest
from electrolites.dlpno import resident_shared_store_gpu as shared

@pytest.mark.parametrize('kind',['pno','triples','triples_energy'])
@pytest.mark.parametrize('graph_mib',[1,32])
def test_complete_cached_graph_responses(kind,graph_mib,monkeypatch,capsys):
    from test_dlpno_resident_shared_store_gpu import test_complete_resident_regions
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS','1')
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB','0')
    monkeypatch.setenv('DLPNO_RESIDENT_READ_CACHE_MIB','4')
    monkeypatch.setenv('DLPNO_RESIDENT_GRAPH_CACHE_MIB',str(graph_mib))
    monkeypatch.setenv('DLPNO_RESIDENT_PRIMAL_FORWARD','1')
    monkeypatch.setenv('DLPNO_ASYNC_SOURCE_REVERSE','0')
    try:
        test_complete_resident_regions(kind,(0,1),'process',True)
        lines=capsys.readouterr().out.splitlines()
        report=json.loads(next(x.split(' ',1)[1] for x in lines if x.startswith('SHARED_RESIDENT_REPORT ')))
        stores=[x['store'] for x in report['statistics']['last_reverse_workers']]
        assert all(x['graph_cache_peak_pool_bytes']<=graph_mib<<20 for x in stores)
        assert all(x['retained_graphs']==0 for x in stores)
        if graph_mib==32:assert sum(x['graph_cache_hits'] for x in stores)>0
        assert sum(x['region_replays'] for x in stores)>0 # later reusable VJPs rebuild exactly
        print('READ_GRAPH_CACHE_REPORT '+json.dumps(dict(graph_mib=graph_mib,report=report)))
    finally:shared.close_pools()

def test_cached_graph_digest_still_checked(monkeypatch):
    from test_dlpno_resident_checkpoint_gpu import test_replay_drift_fails_and_releases
    monkeypatch.setenv('DLPNO_RESIDENT_CHECKPOINT_GRAPHS','1')
    monkeypatch.setenv('DLPNO_RESIDENT_INPUT_CACHE_MIB','0')
    monkeypatch.setenv('DLPNO_RESIDENT_READ_CACHE_MIB','4')
    monkeypatch.setenv('DLPNO_RESIDENT_GRAPH_CACHE_MIB','16')
    try:test_replay_drift_fails_and_releases()
    finally:shared.close_pools()
