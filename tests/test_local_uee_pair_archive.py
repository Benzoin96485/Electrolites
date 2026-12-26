"""Internal constraints and independently reproducible charged archive checks."""
import json
import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.local_uee_pair import CASES, CUTS, DATA


@pytest.fixture(scope='module')
def records():
    data = json.loads(DATA.read_text())
    assert data['aux'] == 'def2-svp-ri' and data['frozen'] == 1
    assert set(data['rows']) == set(CASES)
    return data['rows']


@pytest.mark.parametrize('name', CASES)
def test_equations(records, name):
    row = records[name]
    assert row['name'] == name
    assert row['selection'] == ('uncut' if name == 'limit' else CUTS)
    assert row['t_bytes'] < row['expanded_t_bytes']
    assert_allclose(row['energy'], row['control'], atol=1e-8, rtol=0)
    e, bra = row['neutral'], row['lambda']
    assert e['direct']['cache'] == 0 < e['projected']['cache']
    assert e['action_error'] < 1e-10
    for group in (e, bra):
        dims = [z['dim'] for z in group['steps']]
        assert np.all(np.diff(dims) > 0)
        assert dims[-1] <= e['full']
        assert max(np.atleast_1d(group['steps'][-1]['residual'])) < 1e-8
        assert max(z['projected'] for z in group['steps']) < 1e-9
    for k, step in enumerate(e['steps']):
        assert np.all(np.array(step['right_control']) <= np.array(step['residual'])+1e-8)
        if k:
            assert sorted(step['order']) == [0, 1] and all(step['accepted'])
            assert min(step['scores']) > .98
    assert not e['warnings']
    assert_allclose(e['steps'][-1]['energy'], e['limit'], atol=1e-8, rtol=0)
    if name in ('small', 'triplet', 'limit'):
        assert_allclose(e['limit'], e['explicit'], atol=1e-8, rtol=0)
        assert max(z['full_check'] for z in e['steps']) < 1e-9
    assert bra['steps'][-1]['lambda_error'] < 1e-8
    assert e['steps'][0]['dim'] == bra['steps'][0]['dim']
    if name == 'limit':
        assert bra['reference_singles'] < 1e-8
        assert e['steps'][0]['dim'] == e['full']
    else:
        assert max(e['steps'][0]['residual']) > .1
        assert bra['steps'][0]['residual'] > .05
        assert bra['reference_singles'] > 1e-3
    assert set(row['charged']) == {'IP_alpha', 'IP_beta', 'EA_alpha', 'EA_beta'}
    for channel in row['charged'].values():
        assert len(channel['steps']) == len(bra['steps'])
        for z in channel['steps']:
            diff = np.max(abs(np.subtract(z['residue'], channel['exact_residue'])))
            assert_allclose(diff, z['residue_error'], atol=1.1e-11, rtol=1e-5)
            assert z['charged_error'] < 1e-8
        assert max(z[k] for k in ('residue_error', 'pole_error', 'ground_error')) < 1e-8


def test_charged_comparison(records):
    ip = json.loads(DATA.with_name('local_ueom_orca7.json').read_text())
    ea = json.loads(DATA.with_name('local_uea_orca7.json').read_text())
    sample = records['limit']
    assert sample['atom'] == ip['atom'] == ea['meta']['atom']
    for key, row in sample['charged'].items():
        sector, spin = key.split('_')
        if sector == 'IP':
            target = ip['limit']['electrolites'][spin]
            ref = {'direct': ip['limit']['orca'][spin]['energy']}
        else:
            target = ea['host']['0_'+spin]['canonical']
            ref = {t: ea['external'][t+spin.title()]['energy']
                   for t in ('BTzero', 'RIunfiltered')}
        assert_allclose(row['energy'], target['energy'][:2], atol=1e-8, rtol=0)
        assert_allclose(row['steps'][0]['residue'], target['residue'][:2], atol=1e-8, rtol=0)
        assert max(row['archive'].values()) < 1e-8
        for tag, energies in ref.items():
            assert_allclose(np.subtract(row['energy'], energies[:2]), row['orca_delta'][tag],
                            atol=1e-10, rtol=0)


def test_resident_links(records):
    data = json.loads(DATA.with_name('local_uee_pair_gpu.json').read_text())
    assert data['threads'] == 2
    for sample in data['rows']:
        info = records['small' if sample['basis'] == '6-31g' else 'qro']['neutral']
        dim = info['full'] if sample['full'] else info['steps'][0]['dim']
        assert sample['dim'] == dim and sample['error'] < 1e-10
        a, b = sample['cpu'], sample['gpu']
        assert b['resident_bytes'] >= b['cache_bytes'] == a['cache_bytes'] > 0
        for side in (a, b):
            assert set(side['batches']) == {'2', '8'}
            assert side['setup_s'] > 0
            for timing in side['batches'].values():
                assert timing['first_s'] > 0 and timing['median_s'] > 0
