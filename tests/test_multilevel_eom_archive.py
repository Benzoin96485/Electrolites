"""Shape, assignments and provenance of compact fragment EOM controls."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import multilevel_eom as bm


def test_orca_controls():
    data = json.loads(bm.DATA.read_text())
    rows = data['orca7']
    assert data['atom'] == bm.GEOMETRY
    assert data['basis'] == bm.BASIS and data['auxiliary'] == bm.AUX
    assert len(rows) == 46 and rows.keys() == dict(bm.inputs()).keys()
    for channel in ('IP', 'EA', 'IP_alpha', 'IP_beta'):
        a, b = (rows[channel+'_'+x] for x in ('normal', 'uniform'))
        assert a['energy'] == b['energy'] and a['pairs'] == b['pairs']
        assert len(a['energy']) == 3 and not a['cutoffs']
        assert len(b['cutoffs']) == 3
    for sector in ('IP_', 'EA_'):
        default, loose, hf, mp2 = (rows[sector+k] for k in ('hf_default', 'loose', 'hf', 'mp2'))
        assert rows[sector+'duplicate'] == rows[sector+'duplicate_reverse'] == default
        assert rows[sector+'hf_loose2'] == hf
        assert default['pairs'] == 17 and hf['pairs'] == 10 and loose['pairs'] == 20
        assert default['cutoffs']['1 <-> 2'][0] == 1e-4
        assert hf['cutoffs']['1 <-> 2'][0] == 1e-3
        assert hf['cutoffs']['2 <-> 2'] == 'HF'
        assert mp2['cutoffs']['2 <-> 2'][-1] == 'MP2'
        assert hf['strong'] == mp2['strong'] and hf['energy'] == mp2['energy']
        assert abs(hf['corrected']-mp2['corrected']) > .19
    assert rows['EA_loose']['cutoffs']['2 <-> 2'][-1] == 3.003e-12
    assert rows['EA_singles']['cutoffs']['2 <-> 2'][-1] == 3.e-8
    assert rows['IP_hf_other']['energy'][0]-rows['IP_hf']['energy'][0] > .05


def test_ambiguous_dense_assignments():
    data = json.loads(bm.DATA.with_name('multilevel_eom_dense_ip.json').read_text())
    for key in ('rhf', 'alpha', 'beta'):
        row = data[key]
        assert len(row['energy']) == 8 and row['projected'] < 1e-10
        assert_allclose(row['energy'][:4], row['davidson'], atol=1e-9, rtol=0.)
    assert data['rhf']['order'] == [0, 2, 1, 3]
    assert not data['rhf']['accepted'][1] and data['rhf']['score'][1] < .7
    assert data['alpha']['order'] == [0, 1, 2, 4]
    assert all(data['alpha']['accepted']) and data['alpha']['score'][3] > .9


@pytest.mark.parametrize('shell, profiles', [('rhf', 10), ('qro', 6)])
def test_resolution_and_tracking(shell, profiles):
    data = json.loads(bm.DATA.read_text())[shell]
    assert len(data) == profiles
    for name, calc in data.items():
        assert len(calc['labels']) == 8 and set(calc['labels']) == {0, 1}
        assert len(calc['results']) == 4
        if name.startswith('hf'):
            diag = calc['diagnostics']
            assert diag['retained'] <= 1e-9 < diag['full']
        else:
            assert calc['diagnostics'] is None
        for channel, row in calc['results'].items():
            assert row['projected'] < 1e-7
            assert len(row['energy']) == len(row['full']) == len(row['first_fragment']) == 4
            assert np.all(np.isfinite(row['energy'])) and np.all(np.diff(row['energy']) > 0.)
            singles = 38 if channel.startswith('EA') else 7 if 'beta' in channel else 8
            assert row['dim'] == singles + np.sum(row['doubles'])
            assert row['doubles'][1][0] == 0
            if name != 'normal':
                assert sorted(row['order']) == list(range(4))
                assert len(row['accepted']) == len(row['score']) == 4
    normal = data['normal']
    ip = 'IP' if shell == 'rhf' else 'IP_alpha'
    assert normal['koopmans'][ip]['first_fragment'][0] > .95
    assert normal['results'][ip+'_ground']['first_fragment'][0] > .95
    if shell == 'rhf':
        assert not data['hf']['results']['IP_ground']['accepted'][1]
        large, small = (data[x]['results']['EA_ground'] for x in ('diagonal', 'loose'))
        assert large['dim'] > small['dim']


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_directed_refinement(sector):
    data = json.loads(bm.DATA.with_name('multilevel_eom_refine.json').read_text())[sector]
    target = data['full']
    assert max(target['full']) < 1e-7
    steps = [data[str(i)] for i in range(6)]
    for step in steps:
        assert all(step['accepted']) and step['dim'] < target['dim']
        aligned = np.array(step['energy'])[step['order']]
        assert_allclose(aligned-target['energy'], step['delta'], atol=2e-10, rtol=0.)
    for a, b in zip(steps, steps[1:]):
        idx = a['largest'] if sector == 'IP' else [a['largest']]*2
        assert np.unravel_index(np.argmax(a['peak']), (2, 2)) == tuple(idx)
        delta = np.subtract(b['doubles'], a['doubles'])
        assert delta[tuple(idx)] == delta.sum() > 0
    assert max(abs(np.array(steps[-1]['delta']))) < .00013
    assert max(steps[-1]['full']) < .03
