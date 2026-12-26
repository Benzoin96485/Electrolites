"""Recorded spin-sector controls and memory measurements, with source checks."""
import json

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.local_ueom_pair import CONTROLS, DATA, SECTORS, SPINS
from benchmarks.local_ueom_pair_gauge import OUT, validate


def test_boys_saddle_control():
    data = json.loads(OUT.read_text())
    validate(data)
    a, b = (data['rows'][name] for name in ('cpu', 'gpu'))
    for row in (a, b):
        assert row['boys']['stationary_residual'] < 1e-8
        assert row['strong'] == 4+2*sum(abs(e) > data['options']['T_CUT_PAIRS']
                                        for e in row['pairs'].values())
    assert a['boys']['scaled_curvature'] < -1
    assert b['boys']['scaled_curvature'] > 0
    assert max(a['boys']['plane_gains']) > 1.5
    assert max(b['boys']['plane_gains']) < 1e-12
    assert abs(a['lmp2']-b['lmp2']) < 1e-9
    delta = np.asarray(a['IP_beta']['energy'])-b['IP_beta']['energy']
    assert min(abs(delta)) > .03


def test_replay_controls():
    rows = json.loads(CONTROLS.read_text())['rows']
    ip = json.loads(DATA.with_name('local_ueom_orca7.json').read_text())
    ea = json.loads(DATA.with_name('local_uea_orca7.json').read_text())
    assert len(rows) == 8
    for sector in SECTORS:
        for spin in SPINS:
            for label in (sector.lower(), 'limit'):
                x = rows[f'{label}_{sector}_{spin}']
                e = np.asarray(x['energy'])
                if sector == 'IP':
                    a = ip['limit' if label == 'limit' else 'pno']
                    target = a['electrolites'][spin]
                    assert_allclose(x['orca_direct_delta'], e-a['orca'][spin]['energy'][:2],
                                    atol=1e-10, rtol=0.)
                elif label == 'limit':
                    target = ea['host']['0_'+spin]['bt']
                    for name in ('RIunfiltered', 'BTzero'):
                        external = ea['external'][name+spin.title()]
                        assert external['status'] == 'normal'
                        assert_allclose(x['orca_'+name+'_delta'], e-external['energy'][:2],
                                        atol=1e-10, rtol=0.)
                else:
                    target = ea['host']['0.0001_'+spin]['local']
                    assert not any(k.startswith('orca_') for k in x)
                assert x['retained'] == target['dim']
                assert x['projected'] < 1e-8
                assert (x['retained'] == x['full']) == (label == 'limit')
                assert_allclose(e, target['energy'][:2], atol=1e-7, rtol=0.)
                assert_allclose(x['residual'], target['residual'][:2], atol=1e-7, rtol=0.)


def test_spin_chain_records():
    rows = json.loads(DATA.read_text())['rows']
    expected = {(n, s, t) for n in (0, 1, 2) for s in SECTORS for t in SPINS}
    assert {(x['waters'], x['sector'], x['spin']) for x in rows} == expected
    assert len(rows) == len(expected)
    for x in rows:
        prior, cache, direct = (x[k] for k in ('back_transform', 'projected', 'direct'))
        assert x['nocc'][0] == x['nocc'][1]+1 == 4*(1+x['waters'])
        assert x['nvir'][0]+1 == x['nvir'][1]
        assert x['boys']['scaled_curvature'] >= -1e-8
        assert x['boys']['stationary_residual'] < 1e-9
        assert x['retained'] < x['full']
        assert x['projected_residual'] < 1e-8
        assert cache['energy_error'] < 1e-8 and cache['residual_error'] < 1e-8
        assert direct['action'] == 8*x['retained']
        assert cache['action'] == prior['action']
        for mode in (cache, direct):
            assert mode['ao_eri'] == 0
            assert mode['amplitudes']+mode['frames'] < prior['amplitudes']
            assert mode['action_error'] < 1e-10 and mode['diagonal_error'] < 1e-10
        if x['waters'] == 0:
            assert x['pyscf_error'] < 1e-10
        if x['waters'] == 2:
            assert prior['ao_eri'] > 0
            assert direct['peak_with_actions'] < prior['peak_with_actions']-prior['ao_eri']
