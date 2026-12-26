"""Numerical gates on the independent water and occupied-panel chain controls."""
import json

from numpy.testing import assert_allclose

from benchmarks.local_eom_pair import DATA, ORCA


def test_water_limit_and_matched_external_rows():
    data = json.loads(DATA.read_text())['water']
    original = json.loads(ORCA.read_text())
    for cut, row in data.items():
        for sector in ('IP', 'EA'):
            for label in ('local', 'bt'):
                x = row[sector+'_'+label]
                assert x['projected'] < 1e-8 and x['fixed_t_error'] < 1e-8
                bt = original['electrolites']['dlpno'][cut][sector][label]
                assert x['retained'] == bt['dim']
                assert_allclose(x['energy'], bt['energy'], atol=1e-8, rtol=0.)
                key = label+'_'+(cut if float(cut) else 'tight')
                assert key == x['orca_key']
                orca = original['orca'][sector][key]
                assert orca['version'] == '7.0.0'
                assert_allclose([a-b for a, b in zip(x['energy'], orca['energy'])],
                                x['orca_delta'], atol=1e-10, rtol=0.)
                if not float(cut):
                    assert x['full'] < 1e-8 and x['canonical_error'] < 1e-7
                elif label == 'local':
                    assert x['full'] > .05 and x['canonical_error'] > 1e-3


def test_chain_memory_and_projection():
    rows = json.loads(DATA.read_text())['chains']
    table = {(x['waters'], x['sector'], x['missing']): x for x in rows}
    assert len(table) == len(rows) == 12
    for (n, sector, missing), x in table.items():
        assert x['strong'] == 16*n
        assert x['retained'] < x['full']
        assert x['projected_residual'] < 1e-8
        assert x['projected']['energy_error'] < 1e-8
        assert x['projected']['residual_error'] < 1e-8
        assert x['direct']['action'] == x['retained']*8
        for mode in ('direct', 'projected'):
            m = x[mode]
            assert m['action_error'] < 1e-10 and m['diagonal_error'] < 1e-10
            assert m['frames']+m['amplitudes'] < x['back_transform']['amplitudes']
            if n == 1:
                assert m['energy_error'] < 1e-8 and m['residual_error'] < 1e-8
        if n <= 2:
            assert x['pyscf_error'] < 1e-10 and x['pyscf_residual_error'] < 1e-10
        if n == 4:
            assert x['direct']['peak_with_actions'] < .5*x['back_transform']['peak_with_actions']
    for sector in ('IP', 'EA'):
        for n in (1, 2):
            a, b = (table[n, sector, key] for key in ('mp2', 'zero'))
            assert a['retained'] == b['retained']
            if n == 1:
                assert a['energy'] == b['energy']
            else:
                assert abs(a['energy'][0]-b['energy'][0]) > 1e-5
