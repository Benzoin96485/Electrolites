"""Check the same-domain controls, timings and measured allocator peaks."""
import json

import numpy as np

from benchmarks.local_ee_pair_links import BACKENDS, BATCH_MB, DATA, payback


def test_batched_link_records():
    data = json.loads(DATA.read_text())
    assert set(data) == set(BACKENDS)
    systems = {'uhf', 'singlet', 'triplet'}
    for kind, backend in data.items():
        assert set(backend['rows']) == systems | {s+'_full' for s in systems}
        for name, series in backend['rows'].items():
            ref = data['cpu']['rows'][name]
            assert series['dim'] == ref['dim'] > 0
            if name in systems:
                assert series['dim'] < backend['rows'][name+'_full']['dim']
            for label in ('batched', 'separate'):
                row = series[label]
                solve = row['solve']
                assert solve['residual'] < 1e-8 and solve['seconds'] > 0.
                np.testing.assert_allclose(solve['energy'], ref['separate']['solve']['energy'],
                                           atol=1e-8, rtol=0.)
                if kind == 'graph':
                    assert solve['eager'] > 0 and solve['replays'] > 0
                assert set(row['actions']) == {'2', '8'}
                for n, x in row['actions'].items():
                    base = series['separate']['actions'][n]
                    assert x['max_error'] < 1e-10 and x['payload_bytes'] == base['payload_bytes']
                    assert min(x['first_s'], x['setup_s'], x['median_s']) > 0.
                    if label == 'batched':
                        assert x['payback'] == payback(x, base)
                    if kind == 'graph':
                        assert x['replays'] == 10
                mem = row['memory']
                if kind == 'cpu':
                    assert mem is None
                    continue
                assert 0 < mem['setup'] <= mem['setup_peak'] <= mem['peak'] <= mem['reserved']
                assert mem['setup'] <= mem['after_pair'] <= mem['peak']
                if label == 'batched':
                    plan = mem['plan']
                    assert plan['retained_bytes'] > 0 and plan['max_rows'] >= 8
                    assert plan['limit_bytes'] == int(BATCH_MB*1e6)
                    assert not plan['failures']
                    bound = plan['retained_bytes']+plan['max_rows']*plan['work_bytes_per_row']
                    assert bound <= plan['limit_bytes']
                    assert mem['setup'] >= series['separate']['memory']['setup']
