"""CIS curvature, orbital and amplitude response for moving inline charges."""
import json

import numpy as np
import pytest

from benchmarks import cis_charge_control as bench, cis_charge_reference as control

DATA = json.loads(bench.DATA.read_text())


def test_archived_orca_controls_and_two_independent_steps(tmp_path):
    jobs = dict(bench.jobs())
    assert len(jobs) == 477 and DATA.keys() == bench.CASES.keys()
    assert all(' Bohrs ' in text and 'Z_Solver DIIS' in text for text in jobs.values())
    for name, model in bench.CASES.items():
        n = 3*len(model.probes)
        assert DATA[name]['input'] == jobs[name+'-1-freq']
        assert len(DATA[name]['scf']) == 1+n*(n+1)//2
        for state in ('1', '2'):
            row = DATA[name][state]
            assert row['min_overlap'] > .99999 and row['min_mo_overlap'] > .9999
            assert row['min_gap'] > .018
            assert len(row['freq']) == len(DATA[name]['scf'])
            assert np.shape(row['samples']) == (1+4*n, 1+n)
            assert np.shape(row['weights']) == (1+4*n, 2)
            assert abs(row['freq'][0]-row['samples'][0][0]) < 1.e-9
            assert np.isfinite(bench.matrix(row['freq'])).all()
    for item in bench.raw(DATA):
        assert abs(item['delta']) > 1.e-4
        assert item['energy_fd'][0] < 6.e-6 and item['energy_fd'][1] < 2.e-5
        assert item['gradient_errors'][-1] < 2.e-8
    # The two cross derivatives come from different probe displacements.
    # Their ordering and the sign of the discrepancy should be unambiguous.
    row = DATA['tetra']['2']
    freq = bench.matrix(row['freq'])
    _, _, fd = bench.differences(row['samples'])
    assert .01282 < freq[1, 5] < .01283
    assert .00771 < fd[-1, 1, 5] < .00772
    assert abs(fd[-1, 1, 5]-fd[-1, 5, 1]) < 1.e-9
    assert freq[1, 5]-fd[-1, 1, 5] > .0051
    deck = jobs['dimers-1-freq']
    (tmp_path/'calc.inp').write_text(deck)
    (tmp_path/'calc.out').write_text('ORCA TERMINATED NORMALLY')
    with pytest.raises(ValueError, match='Input mismatch'):
        bench._read(tmp_path, deck, bench.CASES['dimers'].molecule(), 1)


def test_exact_potential_and_classical_second_derivatives():
    model = bench.CASES['water']
    mol, probes = model.molecule(), np.asarray(model.probes)
    h = .00002
    for fn in control.potential, control.classical:
        _, dv, d2v = fn(mol, probes)
        np.testing.assert_allclose(d2v, d2v.swapaxes(0, 1), rtol=0, atol=1.e-12)
        if fn is control.classical:
            assert np.linalg.norm(d2v[:3, 3:]) > 1.e-3
        else:
            assert not np.count_nonzero(d2v[:3, 3:])
        for i in range(6):
            step = np.zeros_like(probes)
            step[i//3, 1+i%3] = h
            plus, minus = fn(mol, probes+step), fn(mol, probes-step)
            for j, expected in enumerate((dv[i], d2v[i])):
                derivative = (plus[j]-minus[j])/(2*h)
                np.testing.assert_allclose(derivative, expected, rtol=0, atol=3.e-9)


def test_one_channel_factor_and_sign_against_direct_angle_derivatives():
    pytest.importorskip('mpmath')
    from benchmarks.cis_single_channel_reference import independent
    probes = ((.45, 1.1, 0., -.3), (-.35, -1.6, 0., 1.1))
    model = bench.Model('He 0 0 0; H 0 0 1.77', '1s', probes, 1)
    result = control.reference(model)[1]
    simple = [(q, x, z) for q, x, _, z in probes]
    for vector in (np.eye(6)[-1], np.array([.3, .1, -.2, .2, 0., .4])):
        exact = independent(2, 1.6, 1.77, probes=simple, direction=[0, *vector])
        shift = -2*exact['multiplier']*exact['dtheta']*exact['gap_derivative']
        assert abs(vector @ result['hessian'] @ vector-exact['singlet']['curvature']) < 1.e-10
        assert abs(vector @ result['estimate'] @ vector-shift) < 1.e-10
        assert abs(vector @ result['prediction'] @ vector-shift) < 1.e-10
    assert abs(result['amplitude']).max() < 1.e-11


def test_multiorbital_predictions_and_held_out_6_31g():
    rows = list(bench.compare(DATA))
    assert len(rows) == 18
    for row in rows:
        assert row['backend'] == 'cpu'
        assert max(row['energy_error'], row['ground_energy_error'],
                   row['ground_hessian_error'], row['gradient_error']) < 1.e-8
        assert row['gradient_fd'][0] < 1.e-5
        assert row['gradient_fd'][1] < 3.e-6
        assert row['gradient_fd'][2] < 1.e-8
        assert row['energy_fd'][0] < 6.e-6 and row['energy_fd'][1] < 2.e-5
        assert row['c_errors'][2] < 4.e-8 and row['omega_errors'][2] < 2.e-8
        assert row['original'] > 1.e-4 and row['orbital'] > 4.e-5
        assert row['projected'] < 1.e-8
        if row['holdout']:
            # The amplitude prediction fails on both roots of both held-outs.
            assert row['cp_iteration'] > 0
            assert 1.e-5 < row['remaining'] < 8.e-5
        else:
            assert row['cp_iteration'] == 0 and row['remaining'] < 5.e-10
        if row['name'] in ('dimers', 'cation', 'anion', 'tetra'):
            s = row['stationary']
            assert s['orbital_norm'] < 1.e-10 and abs(s['original']) < 1.e-11
            assert abs(s['projected']) > 1.e-5 and abs(s['fd_error']) < 5.e-9
            assert abs(s['estimate']-s['projected']) < 1.e-9


def test_reoptimized_two_probe_orbital_and_gradient_response():
    model = bench.CASES['dimers']
    result = control.reference(model)
    check = control.reoptimized(model)
    assert check['min_overlap'] > .99999
    assert check['u_errors'][-1] < 1.e-8 and check['f_errors'][-1] < 1.e-8
    for state in (1, 2):
        records = check['samples'][state]
        np.testing.assert_allclose(records, DATA['dimers'][str(state)]['samples'], rtol=0, atol=1.e-9)
        slope, diag, fd = bench.differences(records)
        row = result[state]
        np.testing.assert_allclose(slope[-1], row['gradient'], rtol=0, atol=1.e-8)
        np.testing.assert_allclose(diag[0], np.diag(row['hessian']), rtol=0, atol=2.e-6)
        np.testing.assert_allclose(fd[-1], row['hessian'], rtol=0, atol=1.e-8)


def test_potential_derivatives_span_the_small_symmetric_ao_spaces():
    for name in ('cation', 'anion', 'tetra'):
        model = bench.CASES[name]
        mol = model.molecule()
        _, fields, _ = control.potential(mol, model.probes)
        i, j = np.tril_indices(mol.nao)
        assert np.linalg.matrix_rank(fields[:, i, j], tol=1.e-8) == len(i)


def test_followups_and_hexagonal_spectators():
    from benchmarks import cis_charge_invariance as extra
    archive = json.loads(extra.DATA.read_text())
    assert archive.keys() == extra.CASES.keys()
    assert len(dict(extra.jobs())) == 140
    for result in extra.compare(archive):
        name = result['name']
        state = result['state']
        row = archive[name][str(state)]
        assert result['energy_error'] < 1.e-8 and row['gap'] > .018
        assert result['projected'] < 1.e-8
        if name in ('h4', 'cation'):
            assert result['cp_iteration'] == 0 and result['remaining'] < 1.e-9
            continue
        assert result['energy_change'] < 1.e-9 and result['analytic_change'] < 1.e-10
        if name in ('bentall', 'benttight', 'lihall', 'lihtight'):
            assert abs(result['freq_change']) < 1.e-8 and result['remaining'] > 1.e-5
            continue
        assert result['ring_norm'] < 3.e-12 and result['gradient_change'] < 1.e-9
        assert row['overlap'] > .99999
        if name == 'zero':
            assert result['cp_iteration'] == 2 and abs(result['freq_change']) < 1.e-12
        else:
            assert result['cp_iteration'] == 1 and result['orbital'] < 1.e-8
            expected = 1.67320e-4 if state == 1 else 1.97648e-4
            assert abs(result['freq_change']-expected) < 1.e-8
            assert result['peak'] == ([5, 5] if state == 1 else [0, 0])
        if name in extra.DISPLACED:
            assert np.shape(row['samples']) == (25, 7)
            assert result['gradient_fd'][2] < 1.e-8
            assert result['fd_change'] < 1.e-8
