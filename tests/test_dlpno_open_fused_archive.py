"""Recheck the domain selections and slopes independently of the GPU timers."""
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.dlpno_open_alkyl import check_derivative
from benchmarks.dlpno_open_capacity import molecule
from benchmarks.dlpno_open_spatial import displacement


@pytest.mark.parametrize('case', ['ch3', 'ch3_dz', 'ethyl'])
def test_fresh_cpu_triples_directions(case):
    folder = Path(__file__).parents[1]/'benchmarks/data'
    data = json.loads((folder/'dlpno_open_fused_sources_20261216.json').read_text())
    sample = data['cpu_directions'][case]
    gradient = np.array(sample['gradient'])
    v = displacement(len(gradient), seed=472)
    np.testing.assert_allclose(sample['direction'], v, atol=1.e-13, rtol=0.)
    assert sample['step'] == 1.e-4 and sample['max_change'] < 2.e-9
    assert np.max(abs(gradient.sum(axis=0))) < 1.e-8
    for name in ('total', 'triples', 'iterative'):
        check = sample['checks'][name]
        fd = (check['plus']-check['minus'])/(2*sample['step'])
        if name == 'total':
            assert abs(np.vdot(v, gradient)-check['analytical']) < 1.e-13
        assert abs(fd-check['finite_difference']) < 1.e-13
        assert abs(check['analytical']-fd) < 2.e-8


def test_fused_cartesian_gradients():
    folder = Path(__file__).parents[1]/'benchmarks/data'
    data = json.loads((folder/'dlpno_open_fused_cartesian_20261216.json').read_text())
    path = folder/data['energy_record']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == data['energy_record_sha256']
    ref = json.loads(path.read_text())
    h = data['step_bohr']
    assert h == ref['step_bohr'] == 1.e-4
    assert len(ref['cases']) == 6
    for name in ('original', 'translated'):
        samples = data[name]['cases']
        for sample, reference in zip(samples, ref['cases'], strict=True):
            assert all(sample[k] == reference[k] for k in ('spin', 'reference', 'basis'))
            assert sample['df'] == reference['df_scf'] and not reference['changed_selections']
            assert abs(sample['tot']-reference['t1_total_energy_hartree']) < 2.e-8
            delta = np.asarray(reference['t1_plus_hartree'])-reference['t1_minus_hartree']
            np.testing.assert_allclose(sample['gradient'], delta/(2*h), atol=2.e-8, rtol=0.)
        center = samples[2]
        assert center['spin'] == 2 and center['reference'] == 'rohf'
        tri = data[name]['triplet']
        displaced = tri['offset_displacements']
        assert [point['rank'] for point in displaced] == list(range(6, 24))
        assert all(p[k] == center[k] for k in ('pivots', 'passes') for p in displaced)
        same = np.array([p['signature'] == center['signature'] for p in displaced])
        if name == 'original':
            assert tri['changed_signature_fields'] == {'6': [12], '7': [12]}
            assert not same[:2].any() and same[2:].all()
        else:
            assert same.all() and tri['tail_pairs'] == 0
        accepted = same.reshape(3, 3, 2).all(axis=-1)
        fd = (np.asarray(tri['plus'])-tri['minus'])/(2*h)
        np.testing.assert_allclose(np.asarray(center['gradient'])[accepted], fd[accepted],
                                   atol=2.e-8, rtol=0.)
    for x, y in zip(data['original']['cases'], data['translated']['cases'], strict=True):
        np.testing.assert_allclose(x['gradient'], y['gradient'], atol=2.e-9, rtol=0.)


def test_fused_c12_same_device_count():
    folder = Path(__file__).parents[1]/'benchmarks/data'
    data = json.loads((folder/'dlpno_open_fused_c12_20261216.json').read_text())
    protocol = data['protocol']
    path = folder/protocol['energy_record']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['energy_record_sha256']
    ref = json.loads(path.read_text())
    base, fused = (data['runs'][k] for k in ('base', 'all'))
    assert base['host'] == fused['host'] and base['job'] == fused['job']
    assert set(base['affinity']).isdisjoint(fused['affinity'])
    assert set(base['pci']).isdisjoint(fused['pci'])
    assert not base['source_check'] and fused['source_check']
    assert base['links'] == fused['links']
    panels = fused['overlap_panels']
    assert sum(s['reverse_rows'] for s in panels['shards']) == panels['links']
    for s in panels['shards']:
        assert s['forward_rows'] == s['reverse_rows'] > 0
        assert s['resident_bytes'] <= panels['resident_limit_bytes']
    for run in (base, fused):
        assert len(run['pci']) == 2 and abs(run['energy_error']) < 2.e-8
        assert all(max(r.values()) < 1.e-8 for r in run['residuals'].values())
        g = np.array(run['gradient'])
        assert g.shape == (37, 3) and np.max(abs(g.sum(axis=0))) < 1.e-8
        for other in ref['runs'].values():
            assert run['parent_sha256'] == other['parent_sha256']
            np.testing.assert_allclose(g, other['gradient'], atol=2.e-9, rtol=0.)
        # Retain every matched branch, including direct total-energy
        # differences that lose precision at the smallest steps.
        rows = iter(run['checks'])
        for group in ref['finite_difference']['directions']:
            v = displacement(len(g), seed=group['seed'])
            projected = np.vdot(g, v)
            e = {p['delta']: p['energy'] for p in group['reference_only']['displacements']}
            slopes = [(e[h]-e[-h])/(2*h) for h in (2.e-3, 1.e-3, 5.e-4)]
            extrapolated = np.array([(4*b-a)/3 for a, b in zip(slopes, slopes[1:])])
            for ck in group['checks']:
                if not ck['branches_match']:
                    continue
                row = next(rows)
                h, p, m = ck['step_bohr'], ck['plus'], ck['minus']
                assert row['step_bohr'] == h and row['seed'] == group['seed']
                assert p['branches_match'] and m['branches_match']
                raw = (p['energy']['tot']-m['energy']['tot'])/(2*h)
                corr = (p['energy']['corr']-m['energy']['corr'])/(2*h)
                assert abs(projected-raw-row['raw_error']) < 1.e-13
                assert row['raw_accepted'] == (abs(projected-raw) <= 2.e-8)
                if ck['accepted']:
                    check_derivative(g, v, p['energy']['tot'], m['energy']['tot'], h)
                np.testing.assert_allclose(projected, extrapolated+corr, atol=2.e-8, rtol=0.)
                np.testing.assert_allclose(projected-extrapolated-corr, row['split_errors'],
                                           atol=1.e-13, rtol=0.)
        assert next(rows, None) is None
    np.testing.assert_allclose(base['gradient'], fused['gradient'], atol=2.e-9, rtol=0.)


def _directions(ref, parent_sha256):
    for check in ref['fd']:
        center, plus, minus = (check[k] for k in ('center', 'plus', 'minus'))
        assert check['branches_match'] and center['delta'] == 0
        assert plus['delta'] == -minus['delta'] == 1e-4
        for point in (center, plus, minus):
            assert point['parent_sha256'] == parent_sha256
            assert point['scf_stable'] and point['min_overlap'] > .999
            for key in ('signature', 'mp2_ranks', 'pivots', 'tno_passes', 'crude_prescreen', 'lmp2_pnos'):
                assert point[key] == center[key]
        yield (displacement(ref['atoms'], seed=check['seed']),
               plus['energy']['tot'], minus['energy']['tot'], plus['delta'])


@pytest.mark.parametrize('case', ['c3', 'c5'])
def test_saved_fused_responses(case):
    folder = Path(__file__).parents[1]/'benchmarks/data'
    archive = json.loads((folder/'dlpno_open_fused_sources_20261216.json').read_text())
    protocol = archive['protocol']
    path = folder/protocol['energy_record']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['energy_record_sha256']
    row = archive['cases'][case]
    ref = json.loads(path.read_text())['cases'][case]
    np.testing.assert_allclose(molecule(case).atom_coords(), ref['geometry_bohr'], atol=1e-12, rtol=0.)
    directions = list(_directions(ref, row['parent_sha256']))
    assert len(directions) == (1 if case == 'c3' else 2)
    gradients = [np.asarray(ref['runs']['one']['gradient'])]
    runs = row['runs']
    assert {'s3_base', 's3_all'} <= runs.keys()
    if case == 'c5':
        assert runs['s3_allsolo']['devices'] == 1
        assert all(runs[k]['devices'] == 2 for k in ('s3_base', 's3_base2', 's3_all', 's3_all2'))
    for tag, run in runs.items():
        stage, name = tag.split('_')
        active = run['active_blocks']
        assert active['fused_vjp'] == (not name.startswith('base'))
        assert active.get('fused_ring', False) == (stage == 's3' and name.startswith('all'))
        assert run['verification_in_source_sweep'] == name.startswith('all')
        assert abs(run['energy_error']) < 2e-8
        assert all(max(r.values()) < 1e-8 for r in run['residuals'].values())
        assert run['spin_links'] == runs['s3_base']['spin_links']
        for key in ('triples_reverse_rows', 'mixed_ring_reverse_rows'):
            assert len(run[key]) == run['devices'] and min(run[key]) > 0
            assert sum(run[key]) == sum(runs['s3_base'][key])
        assert sum(run['triples_reverse_rows']) == 2*ref['spin_triples']
        panel = run['overlap_panels']
        assert bool(panel) == name.startswith(('all', 'joint'))
        if panel:
            shards = panel['shards']
            assert len(shards) == run['devices']
            assert panel['largest_tile_bytes'] <= panel['workspace_bytes']
            assert sum(s['forward_rows'] for s in shards) == panel['links']
            for s in shards:
                assert s['forward_rows'] == s['reverse_rows'] > 0
                assert 0 < s['resident_bytes'] <= panel['resident_limit_bytes']
        g = np.asarray(run['gradient'])
        gradients.append(g)
        assert g.shape == (ref['atoms'], 3)
        assert np.max(abs(g.sum(axis=0))) < 1e-8
        for args, error in zip(directions, run['fd_errors'], strict=True):
            assert abs(check_derivative(g, *args)['error']-error) < 1.e-13
    change = max(np.max(abs(a-b)) for a, b in combinations(gradients, 2))
    assert change == row['max_abs_change'] and change < 2e-9
