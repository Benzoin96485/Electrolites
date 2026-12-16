"""Validate the electronic branches and independently recompute the archived slopes."""
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.dlpno_open_chemistry import CASES, FLAGS, SEED, check_point, molecule
from benchmarks.dlpno_open_metals import reference
from benchmarks.dlpno_open_spatial import displacement
from benchmarks.dlpno_open_triples import _local
from electrolites.dlpno.setup import row_above


ARCHIVE = Path(__file__).parents[1]/'benchmarks/data/dlpno_open_chemistry_20261216.json'
DATA = json.loads(ARCHIVE.read_text())
ROWS = {(r['case'], r['reference'], r['space']): r for r in DATA['rows']}
CARTESIAN = {('nh2', 'rohf'), ('nh2', 'qro'), ('water_cation', 'rohf'),
             ('silylene', 'rohf'), ('so2_anion', 'rohf'), ('n_water', 'rohf')}


def test_quartet_with_empty_dipole_domain():
    # N in this minimal basis can have no selected PAO columns for a local
    # transition dipole. Exercise the actual screening and integral setup.
    d = _local(reference(molecule('n_water')), ensure_minimum=True, MIN_TNOS=1)
    d.setup()
    empty = [i for i in range(d.n) if not len(row_above(d.doi_iu, i, d.opt['T_CUT_DO_PRE']))]
    assert empty
    assert np.isfinite(d._distant_tail_energy)


def test_coverage_and_diagnostic_controls():
    assert DATA['seed'] == SEED == 472 and DATA['level'] == 't1'
    assert set(DATA['flags']) == set(FLAGS)
    assert len(ROWS) == len(DATA['rows'])
    local = [r for r in ROWS.values() if r['space'] == 'local']
    assert len(local) == 34 and {r['case'] for r in local} == set(CASES)
    passed = [r for r in local if r['status'] == 'passed']
    assert len(passed) == 26 and sum(len(r['checks']) for r in passed) == 84
    assert {r['spin'] for r in passed} == {1, 2, 3, 5}
    assert {r['charge'] for r in passed} == {-1, 0, 1}
    assert {r['case'] for r in passed if r['reference'] == 'qro'} == {'nh2', 'water_cation', 'formyl'}
    assert ROWS['cr4f', 'rohf', 'local']['status'] == 'gradient_failed'
    assert ROWS['cr4f', 'rohf', 'pnofull']['status'] == 'passed'
    assert ROWS['no2', 'rohf', 'local']['status'] == 'energy_failed'
    assert ROWS['no2_dz', 'rohf', 'local']['status'] == 'passed'
    far = ROWS['nh2_water', 'rohf', 'local']
    assert far['tail'] == 16 and far['center']['dipole'] < 0.
    check = far['checks'][0]
    assert abs((check['plus']['dipole']-check['minus']['dipole'])/(2*check['step'])) > 1.e-7
    retries = [p for r in passed for q in r['checks'] for p in (q['plus'], q['minus'])
               if p.get('second_order_retry')]
    assert len(retries) == 4


@pytest.mark.parametrize('key', ROWS, ids=['-'.join(k) for k in ROWS])
def test_chemistry_record(key):
    case, mode, space = key
    row = ROWS[key]
    mol = molecule(case)
    assert (mol.charge, mol.spin, mol.basis) == (row['charge'], row['spin'], row['basis'])
    if row['status'] == 'energy_failed':
        assert case in {'co4f', 'no2', 'oxygen', 'nh2_hf'}
        assert row['failure'] and 'candidate' not in row
        return
    center = row['center']
    assert len(row['parent_sha256']) == 64 and center['scf_norm'] <= 1.e-10
    control, candidate = row['control'], row['candidate']
    if row['status'] == 'gradient_failed':
        assert candidate['failure'] == control['failure']
        assert case in {'cr4f', 'no2', 'oxygen'}
        assert not row['checks'][0]['same_branch']
        return

    g = np.asarray(candidate['gradient'])
    assert g.shape == (mol.natm, 3)
    assert not control['fused'] and candidate['fused']
    assert control['links'] == candidate['links'] > 0
    assert set(candidate['devices']) == {'ccsd', 'rings', 'forward', 'adjoint', 'sources', 'overlaps'}
    assert all(ids == [0, 1] for ids in candidate['devices'].values())
    for run in (control, candidate):
        assert run['max_residual'] < 1.e-8 and abs(run['energy_error']) < 2.e-8
        assert np.max(abs(np.sum(run['gradient'], axis=0))) < 1.e-8
        assert np.max(abs(np.cross(mol.atom_coords(), run['gradient']).sum(axis=0))) < 1.e-8
    delta = np.max(abs(g-control['gradient']))
    assert delta < 2.e-9
    if row['status'] == 'changed_branch':
        assert case == 'hs' and 'max_error' not in row
        check = row['checks'][0]
        assert not check['same_branch'] and check['plus']['changed']
        with pytest.raises(RuntimeError, match='selections'):
            check_point(center, check['plus'])
        with pytest.raises(RuntimeError, match='orbitals'):
            check_point(center, check['minus'])
        return

    assert row['status'] == 'passed' and row['max_change'] == delta
    axes = [None]
    if (case, mode) in CARTESIAN:
        axes.extend(range(g.size))
    if case == 'formaldehyde':
        axes.append(None)
    assert [q['axis'] for q in row['checks']] == axes
    errors = []
    for q in row['checks']:
        assert q['same_branch']
        for p in (q['plus'], q['minus']):
            assert not p['changed'] and p['scf_norm'] <= 1.e-10
            check_point(center, p)
        h = q['step']
        fd = (q['plus']['total']-q['minus']['total'])/(2*h)
        slope = (np.vdot(g, displacement(mol.natm, seed=472))
                 if q['axis'] is None else g.flat[q['axis']])
        assert abs(q['fd']-fd) < 1.e-13 and abs(q['analytic']-slope) < 1.e-13
        errors.append(abs(fd-slope))
    assert max(errors) < 2.e-8
    assert abs(row['max_error']-max(errors)) < 1.e-13
