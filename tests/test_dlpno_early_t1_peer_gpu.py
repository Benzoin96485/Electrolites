from types import SimpleNamespace
import pytest
@pytest.mark.parametrize('enabled,devices',[(False,(0,1)),(True,(0,1)),(True,(0,))])
def test_peer_setup_follows_worker_submission(enabled,devices,monkeypatch):
    from electrolites.dlpno import resident_regions_gpu as regions, triples_resident_gpu as triples, mgpu
    events=[]
    pool=SimpleNamespace(statistics={'shared_store':True},prestart=lambda:events.append('prestart'))
    monkeypatch.setattr(regions,'_pool',lambda state:pool)
    monkeypatch.setattr(triples,'configured_devices',lambda:devices)
    monkeypatch.setattr(mgpu,'enable_peer',lambda selected:events.append(('peer',selected)))
    monkeypatch.setenv('DLPNO_RESIDENT_EARLY_START','1')
    monkeypatch.setenv('DLPNO_EARLY_T1_PEER',str(int(enabled)))
    regions.configure(SimpleNamespace())
    assert events==(['prestart',('peer',devices)] if enabled and len(devices)>1 else ['prestart'])
    assert ('early_t1_peer' in pool.statistics)==enabled
