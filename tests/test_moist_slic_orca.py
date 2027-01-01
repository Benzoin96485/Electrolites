"""Independent ORCA 7 controls for charge asymmetry and material response."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks import moist_slic_orca as ref


@lru_cache(maxsize=1)
def data():
    return ref.read()


def test_native_archive():
    archive = data()
    ions = archive['ions']
    fields = archive['fields']
    assert len(ions) == 44 and len(fields) == 46
    assert sum(row.get('points', 0) for row in (*ions.values(), *fields.values())) == 3192
    assert (ions['steps']['steps'], ions['steps']['residual']) == (1, 1.3436e-6)
    for key in ref.REJECTED:
        assert ions[key]['message'] == ref.REJECTED[key][2]
    for key, values in ref.parameter_cases():
        assert (' mu ' in fields[key]['input']) == ('mu' in values)
        assert np.linalg.norm(fields[key]['gradient']) > .01


def test_static_shift_and_explicit_offset():
    ions = data()['ions']
    for ion, charge in [('Na', 1), ('F', -1)]:
        base, shifted = ions[ion+'-SLIC'], ions[ion+'-shift']
        assert base['gas'] == shifted['gas'] and base['surface'] == shifted['surface']
        for key in ('solution', 'dg', 'model'):
            assert abs(shifted[key]-base[key]-charge*.01) < 1.e-12
    for key in ('solution', 'dg', 'model', 'surface'):
        assert ions['Na-SLIC'][key] == ions['Na-tight'][key]
    assert abs(ions['Na-mu']['dg']-ions['Na-SLIC']['dg']+.002158124) < 1.e-10


@pytest.mark.parametrize('ion', list(ref.IONS))
def test_native_ions_and_controls(ion):
    ions = data()['ions']
    cpcm, slic = ref.MANUAL[ion]
    native = [ref.KCAL*ions[ion+'-'+method]['dg'] for method in ('CPCM', 'SLIC')]
    # The one-decimal table and the native GSOLV calculation are distinct data.
    assert (native[1]-native[0])*ref.IONS[ion][0] > 10.
    assert abs(native[0]-cpcm) < .18
    if ion == 'NH4':
        assert -.37 < native[1]-slic < -.36
        for method, expected in [('CPCM', -85.191), ('SLIC', -58.102)]:
            row = ions['NH4-'+method+'-opt']
            assert abs(ref.KCAL*row['dg']-expected) < .001
            xyz = row['geometry']
            assert np.linalg.norm(np.subtract(xyz['gas'], xyz['solution'])) > 1.e-4
    else:
        assert abs(native[1]-slic) < .07
    for method in ('CPCM', 'SLIC'):
        name = ion+'-'+method
        dg = ions[name]['dg']
        assert ions[name+'-unpruned']['dg'] == dg
        assert ref.KCAL*abs(ions[name+'-fine']['dg']-dg) < .083
        assert ref.KCAL*abs(ions[name+'-nori']['dg']-dg) < .0021


@pytest.mark.parametrize('bad', ['units', 'deck', 'failure', 'geometry', 'phase', 'surface',
                                 'size', 'owner', 'weight', 'parameter', 'gradient', 'step'])
def test_malformed_data(bad):
    raw = json.loads(ref.DATA.read_text())
    ions, fields = raw['ions'], raw['fields']
    ion, field = ions['NH4-SLIC'], fields['implicit/center']
    if bad == 'units':
        raw['units']['phi_static'] = 'eV'
    elif bad == 'deck':
        ion['input'] = ref.ion_deck('NH4-CPCM')
    elif bad == 'failure':
        ions['steps']['steps'] = 2
    elif bad == 'geometry':
        ions['NH4-CPCM-opt']['geometry']['solution'].pop()
    elif bad == 'phase':
        ion['solution'] += .1
    elif bad == 'surface':
        field['surface']['cpcm'] = []
    elif bad == 'size':
        field['points'] += 1
    elif bad == 'owner':
        field['surface']['slic'][0][8] = 2
    elif bad == 'weight':
        ion['surface']['slic'][0][5] += .001
    elif bad == 'parameter':
        fields['implicit/alpha+2']['input'] = field['input']
    elif bad == 'gradient':
        fields['explicit/phi_static-1']['gradient'][3] = np.inf
    elif bad == 'step':
        raw['steps']['mu'] *= 2.
    with pytest.raises(ValueError):
        ref._validate(raw)


def verify_ion(name, gpu=False):
    ion, kind = ref.CASES[name]
    row = ref.compare_ion(name, data(), gpu)
    assert row['points'] == (554 if ion == 'NH4' else 170)
    # ORCA and PySCF have different exchange-correlation integration grids.
    assert max(abs(row[key]) for key in ('gas', 'solution')) < 4.e-5
    assert abs(row['dg']) < 1.e-7 and abs(row['model']) < 1.5e-7
    for key, tol in dict(distance=1.e-5, area=5.e-6, switch=1.e-7, width=1.5e-5,
                         potential=1.5e-6, weight=1.e-7).items():
        assert row[key] < tol
    if kind == 'SLIC':
        assert row['apparent'] < 5.e-9
        params, stats = row['parameters'], row['newton']
        assert params['phi_static'] == ref.IONS[ion][0]
        assert ('mu' in params) == (name == 'Na-mu')
        assert stats['converged'] and stats['iterations'] >= 1
        assert stats['relative_residual'] <= (1.e-14 if name == 'Na-tight' else 1.e-10)


@pytest.mark.parametrize('name', list(ref.CASES))
def test_self_consistent_ions(name):
    verify_ion(name)


def verify_parameters(name, gpu=False):
    row = ref.compare_parameters(name, data(), gpu)
    assert row['points'] == 192
    assert abs(row['energy']) < 3.e-10 and row['gradient'] < 2.e-9
    for key in ('distance', 'area', 'switch', 'width', 'potential', 'weight', 'apparent'):
        assert row[key] < 2.e-9
    assert row['errors'].keys() == ref.parameters(name == 'explicit').keys()
    assert max(abs(x) for x in row['errors'].values()) < 2.e-9


@pytest.mark.parametrize('name', ['implicit', 'explicit'])
def test_self_consistent_parameter_scan(name):
    verify_parameters(name)
