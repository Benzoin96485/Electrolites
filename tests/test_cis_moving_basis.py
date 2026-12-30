"""Probe motion isolates the effect of changing the AO basis in singlet CIS."""
import json

import numpy as np
import pytest

from benchmarks import cis_moving_basis as bench

pytest.importorskip('mpmath')


def test_decks_and_jacobian():
    rows = json.loads(bench.DATA.read_text())
    decks = dict(bench.inputs())
    assert rows.keys() == decks.keys() and len(rows) == 124
    for key, inp in decks.items():
        geom = inp.split('* xyz ')[1].splitlines()[1:-1]
        assert len(geom) == 4 and [x[0] for x in geom[-2:]] == ['Q', 'Q']
        assert geom[0].split()[1:4] == ['0', '0', '0']
        assert geom[1].startswith('H 0 0 ') and ' EnGrad\n' in inp
        assert 'Z_Solver DIIS' in inp and 'NRoots 1' in inp
        g = np.asarray(rows[key]['gradient']).reshape(4, 3)
        np.testing.assert_allclose(g.sum(axis=0), 0., atol=2.e-9)
    for _, kind, r, probes in bench.cases():
        jac = bench.tangents(kind, r, probes)['jac']
        d = bench.directions(jac)
        assert tuple(d) == bench.PATHS
        for tag, vec in d.items():
            assert abs(np.linalg.norm(vec)-1.) < 1.e-11
            dt, deo, dev, metric, ds = jac @ vec
            if tag == 'bond':
                assert vec[0] == 1. and abs(dev-deo) > .5
                continue
            assert max(abs(deo), abs(dev)) < 1.e-11
            if tag == 'fixed':
                assert vec[0] == ds == 0. and abs(dt) < 1.e-11
            else:
                assert abs(ds) > .004 and abs(metric) > .002
                correction = dict(frame=0., occupied=-.5, virtual=.5)[tag]
                assert abs(dt+correction*metric) < 1.e-11
    with pytest.raises(ValueError, match='independently'):
        bench.directions(np.zeros((5, 7)))


def test_compensated_curvature():
    rows = list(bench.comparisons(json.loads(bench.DATA.read_text())))
    assert len(rows) == 20
    for row in rows:
        assert row['orbitals'] < 1.2e-11 and row['angle_error'] < 1.e-15
        assert max(row['orbital_error'][-2:]) < 3.e-10
        assert max(map(abs, row['gradient_error'][-2:])) < 1.5e-9
        # Use the coarser extrapolation for total energies, which are
        # printed to only twelve decimals.
        assert abs(row['energy_error'][-2]) < 5.e-7
        assert abs(row['scf_error']) < 6.e-12
        if row['path'] == 'bond':
            assert abs(row['residual']) > .005
        else:
            assert max(map(abs, row['predicted'])) < 1.e-12
            if row['path'] == 'fixed':
                assert abs(row['residual']) < 4.e-12
            elif row['name'] == 'equal-two':
                assert row['residual'] < -1.e-4
            elif row['path'] == 'frame':
                assert abs(row['residual']) > 7.e-7


def test_multiple_orbitals():
    from benchmarks.cis_moving_molecular import results
    records = list(results())
    assert {row['name'] for row in records} == {
        'lih-hf-s1', 'h2co-hf-s1', 'water-hf-s1', 'water-hf-s2'}
    for row in records:
        assert row['cpscf'] < 1.e-10
        assert abs(row['gradient_extrapolated']-row['curvature']) < 1.5e-6
        trials = np.array(row['trials'])
        assert trials.shape == (3, 2) and np.isfinite(trials).all()
        assert np.min(abs(trials-row['residual'])) > .006
        if row['name'] == 'water-hf-s1':
            assert row['residual'] < -.09 and np.all(trials > 0.)
