"""ORCA 7 fluoride grid controls, using scalar references only."""
import json

import numpy as np
import pytest

from benchmarks import composite_3c_grids as b
from benchmarks.composite_3c import DATA as ORIGINAL

ROWS = json.loads(b.DATA.read_text())['rows']


def test_inputs_and_reference_consistency():
    archive = json.loads(ORIGINAL.read_text())['rows']
    assert json.loads(b.DATA.read_text())['grids'] == b.GRIDS | b.EXTRA
    cases = {(key, tag) for key, tag, _ in b.inputs()}
    assert cases == {(key, tag) for key in ROWS for tag in ROWS[key]}
    assert len(cases) == 37
    for key, rows in ROWS.items():
        assert abs(rows['archive']['scf'] - archive[key]['scf']) < 1.e-9
        assert np.ptp([x['total'] - x['scf'] for x in rows.values()]) < 1.e-10
        ne = {'csf': 18, 'kf': 28, 'agf': 28, 'naf_mg': 32}[key.split('_', 1)[1]]
        assert abs(rows['archive']['electrons']-ne) > 1.e-4
        assert abs(rows['rad']['electrons']-ne) < 4.e-6
        assert abs(rows['gcgl']['electrons']-ne) < 2.e-7


def test_frozen_orbital_reconstruction():
    rows = ROWS['B3LYP-3c_csf']
    for x in rows.values():
        fixed = x['fixed']
        assert fixed['metric_error'] < 1.e-12
        assert abs(fixed['non_xc_difference']) < 1.e-9
        grid = fixed['180x4334']
        assert abs(grid['electrons']-18.) < 3.e-8
        assert abs(grid['scf']-fixed['170x2030']['scf']) < 3.e-9
        assert abs(grid['scf']-x['scf']-grid['xc_difference']-fixed['non_xc_difference']) < 1.e-12
    # Merely tightening the basis and integration weight cutoffs has negligible effect.
    assert abs(rows['basis']['scf'] - rows['archive']['scf']) < 1.e-10
    assert rows['archive']['fixed']['180x4334']['xc_difference'] < -1.e-4
    assert rows['gl']['fixed']['180x4334']['xc_difference'] > 1.e-3
    assert abs(rows['gcgl']['fixed']['180x4334']['xc_difference']) < 3.e-7
    assert np.ptp([rows[k]['fixed']['180x4334']['scf'] for k in ('rad', 'dense', 'gcgl')]) < 1.e-10


def test_independent_csf_scf():
    pytest.importorskip('pyscf.dispersion')
    rows = ROWS['B3LYP-3c_csf']
    mf = b.solve('B3LYP-3c', 'csf', (150, 974), basis=b.orca_d('B3LYP-3c'))
    scf = mf.components_3c()['scf']
    assert 1.1e-4 < rows['archive']['scf']-scf < 1.2e-4
    assert abs(rows['rad']['scf']-scf) < 4.e-6
    assert abs(rows['gcgl']['scf']-scf) < 4.e-7
