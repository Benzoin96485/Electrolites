"""ORCA 7 Opt Freq GSOLV, from archived modes to independent optimizations."""
from functools import lru_cache
import json

import pytest

from benchmarks import moist_gsolv_orca as ref


@lru_cache(None)
def data():
    return ref.read()


@pytest.mark.parametrize('name', ref.CASES)
def test_native_tables_and_projectors(name):
    entry = data()['cases'][name]
    for mode in ('frequency', 'hessian'):
        row = ref.compare(name, entry, mode)
        assert abs(row['dgsolv_T']) < 7.e-9
        assert abs(row['thermal']) < 7.e-9
        assert row['max_dgsolv_T'] < 1.5e-8
        assert row['max_frequency'] < .0004
        terms = row['phase_max']
        assert terms['zpe'] < 1.e-8
        assert terms['ts_vib'] < 1.6e-7
        assert max(terms.values()) < 1.6e-7


def test_low_frequency_tables_and_selection():
    records = data()
    result = ref.compare_scaled(records)
    assert result['count'] == 30
    assert max(result['phase_max'].values()) < 4.e-7
    assert result['phase_max']['gibbs'] < 2.e-7
    errors = result['ts_vib_error_by_inertia']
    for key, nonzero, fixed in [('co2-4-base', 3.3036e-5, 9.7194e-5),
                                ('co2-7-low', 4.2706e-4, 1.6940e-3)]:
        assert abs(errors[key]['isotropic']) < 4.e-7
        assert errors[key]['nonzero'] == pytest.approx(nonzero, abs=2.e-8)
        assert errors[key]['fixed'] == pytest.approx(fixed, abs=2.e-8)

    def first(key):
        return records['scaled'][key]['states'][0]

    assert first('water-7-rrho') == first('water-7-rrho1')
    assert first('water-7-base')['selected'] == first('water-7-rrho')['selected'] == [1.31, 1.34]
    assert first('water-7-low')['selected'] == [.55, 1.31, 1.34]
    assert first('water-4-base')['selected'] == [17.50, 41.49, 42.45]
    for tag in ('rrho35', 'q35'):
        cut = first('water-4-'+tag)
        assert cut['selected'] == [41.49, 42.45]
        assert cut['zpe'] < first('water-4-base')['zpe']
        assert cut['u_vib'] < first('water-4-base')['u_vib']
    assert first('co2-7-base')['selected'] == []
    assert first('co2-7-low')['selected'] == [.24, .24, .49, .83]


def test_native_thermal_decomposition():
    cases = data()['cases']
    q, rr, cut = (cases[n] for n in ('h2o2', 'h2o2rr', 'h2o2cut'))
    for p in ('gas', 'solution'):
        a, b, c = (row[p]['states'][0] for row in (q, rr, cut))
        assert a['selected'] == b['selected']
        assert a['selected'][1:] == c['selected']
        assert a['zpe'] == b['zpe'] > c['zpe']
        assert a['u_vib'] == b['u_vib'] > c['u_vib']
        assert a['ts_vib'] != b['ts_vib']
    assert abs(q['summary']['thermal']-rr['summary']['thermal']) > 1.e-6
    assert abs(q['summary']['thermal']-cut['summary']['thermal']) > 5.e-5


@pytest.mark.parametrize('field', ['input', 'geometry', 'hessian', 'temperature', 'summary',
                                    'mass', 'selected', 'factor', 'frequency', 'rejected'])
def test_archive_checks(field, tmp_path):
    records = json.loads(ref.DATA.read_text())
    row = records['cases']['hf-grid']
    scaled = records['scaled']['water-7-base']
    if field == 'input':
        row['input'] = row['input'].replace('TightOpt ', '')
    elif field == 'geometry':
        row['gas']['bohr'][0][0] = float('nan')
    elif field == 'hessian':
        row['gas']['hessian_upper'][-1].clear()
    elif field == 'temperature':
        row['solution']['states'][1]['temperature'] = 265.
    elif field == 'summary':
        row['summary']['thermal'] = 0.
    elif field == 'mass':
        row['solution']['mass'][0] += 1.
    elif field == 'selected':
        scaled['states'][0]['selected'].pop()
    elif field == 'factor':
        scaled['factor'] = 1.
    elif field == 'frequency':
        scaled['frequency'][-1] += .1
    else:
        records['rejected']['message'] = ''
    path = tmp_path/'invalid.json'
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        ref.read(path)


def verify(name, mode='scf', gpu=False):
    if mode == 'optimize':
        pytest.importorskip('geometric')
    row = ref.compare(name, data()['cases'][name], mode, gpu=gpu)
    if mode == 'scf':
        assert max(abs(row[k]) for k in ('e_gas', 'e_solution', 'dgsolv', 'model')) < 1.e-8
        assert row['max_frequency'] < .025
        assert row['max_dgsolv_T'] < 1.e-7
        assert abs(row['thermal']) < 1.e-7
    else:
        assert abs(row['dgsolv']) < 2.e-7
        assert row['max_frequency'] < 1.
        assert row['max_dgsolv_T'] < 2.e-6
        assert abs(row['thermal']) < 2.e-6


@pytest.mark.parametrize('name', ['water-rrho', 'nh2', 'co2', 'h2o2'])
def test_native_scf(name):
    verify(name)


@pytest.mark.parametrize('name', ['water', 'hf-grid'])
def test_independent_relaxation(name):
    verify(name, 'optimize')
