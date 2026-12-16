"""Recheck the source partitions and independent CPU energy differences."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


def test_projection_workspace_fallback():
    from benchmarks.dlpno_open_local import driver
    from electrolites.dlpno.open_triples_projected import ProjectedTile, projected_sources
    from electrolites.dlpno.open_triples_sources import _batches, _estimate, _source_tile
    d = driver()
    d.kernel()
    state = d.nuc_grad_method()._response(d, 't1')
    state.total_energy()
    batch = next(_batches(state, 256 << 20))[:1]
    limit = _estimate(batch)
    tile = ProjectedTile(state, batch, True)
    assert tile.estimate > limit

    def run(budget):
        stats = dict(tiles=0, spin_triples=0, estimated_peak_tile_bytes=0,
                     forward_seconds=0., reverse_seconds=0.)
        (_, output), = projected_sources(state, [batch], True, budget, stats, ())
        return output, stats

    projected, stats = run(tile.estimate)
    assert stats['waves'] == 1 and stats['unprojected_tiles'] == 0
    regular, stats = run(limit)
    assert stats['waves'] == 0 and stats['unprojected_tiles'] == 1
    original = _source_tile(state, batch, True, dict(stats))
    np.testing.assert_array_equal(regular.v, original.v)
    np.testing.assert_allclose(projected.v, original.v, atol=2e-12, rtol=0.)
    scalar, stats = run(limit-1)
    assert scalar is None and stats['tiles'] == 0


@pytest.mark.parametrize('case, tags', [('c3', ['ringwarm', 'warm']),
                                        ('c5', ['base', 'single', 'dual', 'ctrl', 'joint', 'two', 'one'])])
def test_saved_source_gradients(case, tags):
    from benchmarks.dlpno_open_alkyl import check_derivative
    from benchmarks.dlpno_open_capacity import molecule
    from benchmarks.dlpno_open_spatial import displacement

    folder = Path(__file__).parents[1]/'benchmarks/data'
    data = json.loads((folder/'dlpno_open_source_partition_20261216.json').read_text())
    protocol = data['protocol']
    path = folder/protocol['energy_record']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['energy_record_sha256']
    ref = json.loads(path.read_text())['cases'][case]
    mol = molecule(case)
    np.testing.assert_allclose(mol.atom_coords(), ref['geometry_bohr'], atol=1e-12, rtol=0.)
    item = data['cases'][case]
    gradients = [np.asarray(ref['runs']['one']['gradient'])]
    for tag in tags:
        run = item['runs'][tag]
        g = np.asarray(run['gradient'])
        assert g.shape == (mol.natm, 3)
        gradients.append(g)
        assert run['max_residual'] < 1e-8 and abs(run['energy_error']) < 2e-8
        assert np.max(abs(g.sum(axis=0))) < 1e-8
        _, _, rings, triples = run['device_counts']
        if rings:
            info = run['ring']
            assert len(info['shards']) == rings and info['fallback_domains'] == 0
            assert info['largest_tile_bytes'] <= info['workspace_bytes']
            assert all(s['forward_rows'] == s['reverse_rows'] > 0 for s in info['shards'])
            assert sum(s['forward_rows'] for s in info['shards']) == (2596 if case == 'c3' else 7616)
        if triples:
            info = run['triples_sources']
            assert len(info['shards']) == triples
            assert info['unprojected_tiles'] == info['scalar_spin_triples'] == 0
            assert info['estimated_peak_tile_bytes'] <= info['workspace_limit_bytes']
            for phase, count in [('forward', 3), ('reverse', 2)]:
                assert all(s[phase+'_rows'] > 0 for s in info['shards'])
                assert sum(s[phase+'_rows'] for s in info['shards']) == count*ref['spin_triples']
        for check in ref['fd']:
            c, plus, minus = (check[k] for k in ('center', 'plus', 'minus'))
            assert c['parent_sha256'] == item['parent_sha256']
            assert check['branches_match'] and plus['delta'] == -minus['delta'] == 1e-4
            direction = displacement(mol.natm, seed=check['seed'])
            check_derivative(g, direction, plus['energy']['tot'], minus['energy']['tot'], plus['delta'])
    for g, other in combinations(gradients, 2):
        np.testing.assert_allclose(g, other, atol=2e-9, rtol=0.)
    if case == 'c5':
        assert item['runs']['joint']['device_counts'] == [2, 2, 2, 2]
        assert item['runs']['two']['device_counts'] == [1, 1, 2, 2]
        assert item['runs']['one']['device_counts'] == [1, 1, 1, 1]
