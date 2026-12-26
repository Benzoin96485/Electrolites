"""Cross-check fixed EA spectra, payload accounting and device residency."""
import json

from numpy.testing import assert_allclose

from benchmarks.local_eom_ea_cache import CASES, CHAINS, DATA, EXTERNAL, PAIR, POLICIES, UPAIR


def test_archived_cache_layouts():
    records = json.loads(DATA.read_text())
    control = json.loads(EXTERNAL.read_text())
    water = json.loads(PAIR.read_text())['water']['1e-05']['EA_local']
    fields = ('shared', 'legs', 'factor_bytes', 'rotation_bytes', 'correlation_bytes', 'action', 'links')
    count = 0
    for name in CASES+CHAINS:
        cpu = records['cpu'][name]
        gpu = records['gpu'][name]
        assert cpu.keys() == gpu.keys()
        for key, case in cpu.items():
            count += 1
            if name == 'water':
                energy = water['energy']
                assert case['size'] == water['retained']
            elif name in CHAINS:
                if name == 'water4':
                    old = next(row for row in json.loads(PAIR.read_text())['chains']
                               if row['sector'] == 'EA' and row['waters'] == 4)
                else:
                    old = next(row for row in json.loads(UPAIR.read_text())['rows']
                               if row['sector'] == 'EA' and row['waters'] == 2
                               and row['spin'] == key.split('_')[1])
                energy = old['energy']
                assert case['full'] == old['full'] and case['size'] == old['retained']
                assert case['local']['action'] == old['projected']['action']
                assert case['auto']['correlation_bytes'] < case['local']['correlation_bytes']
            else:
                channel, stage = key.rsplit('_', 1)
                old = control[name][channel]
                assert case['full'] == old['full']
                if stage == 'identity':
                    energy = old['exact'][:2]
                    assert case['size'] == case['full']
                    assert case['local']['action'] == old['full_action']
                else:
                    assert stage in ('seed', 'selected')
                    step = old['selected']['steps'][0 if stage == 'seed' else -1]
                    energy = step['energy']
                    assert case['size'] == step['size']
                    assert case['local']['action'] == step['action']
            for record in (case, gpu[key]):
                assert record['size'] == case['size']
                assert record['full'] == case['full']
                assert_allclose(record['energy'], energy, atol=1.e-7, rtol=0.)
                assert record['local']['action'] > record['auto']['action'] >= record['compact']['action']
                for policy in POLICIES:
                    row = record[policy]
                    assert row['policy'] == policy
                    assert row['shared'] <= row['legs']
                    assert row['action_error'] < 2.e-11 and row['diagonal_error'] < 2.e-11
                    assert row['root_error'] < 1.e-8 and max(row['residual']) <= 1.01e-8
                    assert min(row['build_s'], row['first_s'], row['repeat_s']) > 0.
                    assert row['factor_bytes']+row['rotation_bytes']+row['correlation_bytes'] < row['action']
            for policy in POLICIES:
                a, b = case[policy], gpu[key][policy]
                assert all(a[f] == b[f] for f in fields)
                assert a['link_batches'] == a['links']
                assert b['link_batches'] <= b['links']
                if policy == 'local':
                    assert b['link_batches'] == b['links']
                elif name in CHAINS or key == 'EA_identity':
                    assert b['link_batches'] < b['links']
                assert a['traced_peak'] >= a['traced_retained']
                assert b['device']+case['size']*8 == b['action']
                assert b['pool_after'] == b['pool'] >= b['device']
    assert count == 11
    for key in ('EA_alpha_selected', 'EA_beta_selected'):
        ch = records['cpu']['nh2_svp'][key]
        assert ch['auto']['shared'] == ch['auto']['legs']
        assert ch['auto']['action'] < .55*ch['local']['action']
    dimer = records['cpu']['water2']
    assert dimer['EA_seed']['auto']['shared'] == 0
    assert dimer['EA_seed']['compact']['shared'] == 8
    full = dimer['EA_identity']
    assert full['local']['factor_bytes'] == 8*full['auto']['factor_bytes']
    assert full['local']['correlation_bytes'] == 16*full['auto']['correlation_bytes']
