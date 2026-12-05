import json
import pytest
from electrolites.dlpno import resident_shared_store_gpu as shared

@pytest.mark.parametrize('kind',['pno','triples','triples_energy'])
@pytest.mark.parametrize('enabled',[False,True])
def test_hint_remains_fully_differentiable(kind,enabled,monkeypatch,capsys):
    import test_dlpno_resident_shared_store_gpu as base
    for name,value in [('CHECKPOINT_GRAPHS','1'),('INPUT_CACHE_MIB','0'),('READ_CACHE_MIB','4'),('GRAPH_CACHE_MIB','16'),('PRIMAL_FORWARD','0'),('SELECTIVE_GRAPH_CACHE',str(int(enabled)))]:
        monkeypatch.setenv('DLPNO_RESIDENT_'+name,value)
    monkeypatch.setenv('DLPNO_ASYNC_SOURCE_REVERSE','0')
    # Mark regions whose cotangents are deliberately nonzero. The hint must
    # never suppress their complete, selected, reusable or finite-difference VJPs.
    for name in ['prepare_pno','prepare_task']:
        original=getattr(base,name)
        def hinted(*args,_original=original,**kwargs):
            spec,values=_original(*args,**kwargs)
            return dict(spec,prescreen_cache_hint=True),values
        monkeypatch.setattr(base,name,hinted)
    try:
        base.test_complete_resident_regions(kind,(0,1),'process',True)
        lines=capsys.readouterr().out.splitlines()
        report=json.loads(next(x.split(' ',1)[1] for x in lines if x.startswith('SHARED_RESIDENT_REPORT ')))
        stores=[x['store'] for x in report['statistics']['last_reverse_workers']]
        if enabled:
            assert sum(x['forward_cache_bypassed'] for x in stores)>0
            assert sum(x['graph_cache_hits'] for x in stores)==0
            assert sum(x['region_replays'] for x in stores)>0
            assert sum(x['primal_only_forward_regions'] for x in stores)>0
        else:
            assert sum(x['forward_cache_bypassed'] for x in stores)==0
            assert sum(x['graph_cache_hits'] for x in stores)>0
        print('SELECTIVE_CACHE_REPORT '+json.dumps(dict(kind=kind,enabled=enabled,vjp_error=report['vjp_error'],fd_error=report['directional_fd_error'])))
    finally:shared.close_pools()
