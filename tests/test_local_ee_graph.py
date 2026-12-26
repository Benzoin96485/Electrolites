"""Validation of the optional CUDA graph backend without installing PyTorch."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.local_ee_graph import BACKENDS, BUDGET, DATA, payback
from electrolites import local_ee_pair as ree, local_uee_pair as uee
from electrolites._local_ee_graph import optional_backend


@pytest.mark.parametrize('mod', [ree, uee])
def test_optional_import_and_arguments(monkeypatch, mod):
    monkeypatch.setitem(sys.modules, 'torch', None)
    assert optional_backend('projected', 'cpu', None) is None
    assert optional_backend('projected', 'gpu', None) is None
    with pytest.raises(ImportError, match='optional CUDA build'):
        mod.Problem(None, mode='projected', backend='torch')
    with pytest.raises(ValueError, match='projected'):
        mod.Problem(None, backend='torch')
    with pytest.raises(ValueError, match='graph_mb'):
        mod.Problem(None, mode='projected', graph_mb=3.)
    for value in (-1., np.inf, np.nan, True, np.bool_(True), '1'):
        with pytest.raises(ValueError, match='graph_mb'):
            mod.Problem(None, mode='projected', backend='torch', graph_mb=value)
    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    with pytest.raises(RuntimeError, match='CUDA-enabled PyTorch'):
        mod.Problem(None, mode='projected', backend='torch')


def test_no_graph_api(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0)
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda='12.0'), einsum=None,
                            device=lambda *arg: arg, zeros_like=None, empty_like=None)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    with pytest.warns(RuntimeWarning, match='no CUDA graph support'):
        assert optional_backend('projected', 'torch', None).limit == 0
    assert optional_backend('projected', 'torch', 0.).limit == 0


def test_archived_actions_and_payback():
    data = json.loads(DATA.read_text())
    dims = dict(uhf=2352, uhf_full=6292, singlet=1213, triplet=1433)
    assert set(data) == set(BACKENDS)
    for name, dim in dims.items():
        host = data['cpu']['rows'][name]
        for which, table in data.items():
            row = table['rows'][name]
            assert row['dim'] == dim and set(row['batches']) == {'2', '8'}
            solve = row['solve']
            np.testing.assert_allclose(solve['energy'], host['solve']['energy'],
                                       atol=1e-8, rtol=0.)
            assert solve['residual'] < 1e-8 and solve['seconds'] > 0
            if which == 'graph':
                assert solve['replays'] and solve['eager'] and not solve['fallback']
                assert 0 < solve['retained_bytes'] <= BUDGET*1e6
            if which == 'eager':
                assert solve['retained_bytes'] == solve['replays'] == 0
            for n, x in row['batches'].items():
                assert x['max_error'] < 1e-10
                assert x['payload_bytes'] == host['batches'][n]['payload_bytes']
                assert min(x['first_s'], x['setup_s'], x['median_s']) > 0
                if which == 'graph':
                    assert x['replays'] == 10 and 0 < x['retained_bytes'] <= BUDGET*1e6
                    for base in BACKENDS[:-1]:
                        assert x['payback'][base] == [
                            payback(data, name, n, base, include_runtime=cold)
                            for cold in (False, True)]
