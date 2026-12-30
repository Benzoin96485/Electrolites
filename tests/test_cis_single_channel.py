"""A one-dimensional TDA operator still requires orbital response."""
import json
import numpy as np
import pytest

from benchmarks import cis_single_channel as bench

DATA = json.loads(bench.DATA.read_text())


def test_fresh_decks_and_orca_only_controls(tmp_path):
    jobs = dict(bench.jobs())
    assert jobs.keys() == DATA.keys() and len(DATA) == 215
    assert all('Z_Solver DIIS' in text and ' Bohrs ' in text for text in jobs.values())
    assert all('NRoots 1' in text for name, text in jobs.items() if '-scf' not in name)
    for name, info in DATA.items():
        if 'hessian' in info:
            h = bench.matrix(DATA, name)
            assert np.isfinite(h).all()
            np.testing.assert_allclose(h, h.T, rtol=0., atol=1e-9)
        else:
            g = np.array(info['gradient']).reshape(-1, 3)
            np.testing.assert_allclose(g.sum(axis=0), 0., atol=1e-8)
    for case in bench.rows(DATA):
        assert abs(case['gradient_fd'] - case['energy_fd']) < 7.e-6
        if 'num' in case:
            assert abs(case['num'] - case['gradient_fd']) < 5.e-9
        shift = abs(case['freq'] - case['grad_extrap'])
        if case['name'].startswith('h2-'):
            assert shift < 5.e-9
        else:
            assert shift > .019
    x = next(row for row in bench.rows(DATA) if row['name'] == 'heh-2.6')
    assert x['freq'] > .024 and x['gradient_fd'] < -.045 and x['energy_fd'] < -.045

    # An input alone cannot stand in for a successful calculation.
    name = 'heh-1.4-freq'
    (tmp_path / 'calc.inp').write_text(jobs[name])
    (tmp_path / 'calc.out').write_text('ORCA TERMINATED NORMALLY')
    with pytest.raises(ValueError, match='Input mismatch'):
        bench._read(tmp_path, jobs[name])


def test_full_probe_blocks_and_independent_displacements():
    pytest.importorskip('mpmath')
    cases = list(bench.probe_rows(DATA, reference=True))
    assert len(cases) == 12
    assert sum(c['name'].endswith('-two') for c in cases) == 4
    for case in cases:
        assert case['remaining'] < 1e-10 and case['ground_error'] < 1e-10
        assert case['energy_error'] < 2e-10 and case['gradient_error'] < 2e-10
        assert abs(case['grad_extrap'] - case['curvature']) < 4.e-9
        assert abs(case['energy_fd'] - case['curvature']) < 1.e-6
        if abs(case['multiplier']) < 1.e-10:
            assert abs(case['dtheta'][-1]) > .10
            assert case['max_delta'] < 1.e-10
        else:
            assert case['max_delta'] > 1.e-4
    assert max(c['max_delta'] for c in cases) > .005


def test_rhf_angle_derivatives_and_explicit_reoptimization():
    mp = pytest.importorskip('mpmath').mp
    from benchmarks import cis_single_channel_reference as direct

    ref = direct.independent(2, 1.6, 1.4)
    assert ref['stiffness'] > 0 and .19 < ref['dtheta'] < .20
    with mp.workdps(55):
        h = mp.mpf('1.e-8')
        samples = []
        for k in (-1, 0, 1):
            c = direct._coefficients(mp.mpf('1.4') + k*h, 2, mp.mpf('1.6'))
            t = direct._angle(c)
            samples.append([t] + [direct._energy(c, t, s) for s in ('rhf', 'singlet', 'triplet')])
        second = [float((a - 2*b + c) / h**2) for a, b, c in zip(*samples)]
    expected = [ref['ddtheta']] + [ref[s]['curvature'] for s in ('rhf', 'singlet', 'triplet')]
    np.testing.assert_allclose(second, expected, rtol=0., atol=2.e-14)


def check_backend(backend):
    pytest.importorskip('mpmath')
    for case in bench.rows(DATA, backend=backend):
        assert case['ground_error'] < 3e-10
        if 'num_error' in case:
            assert max(case['num_error'], case['scfnum_error']) < 9e-6
        assert abs(case['grad_extrap'] - case['reference']['singlet']['curvature']) < 4e-9
        for state in ('singlet', 'triplet'):
            assert max(case[backend][state]) < 1e-8


def test_two_spin_sectors_vs_arbitrary_precision():
    check_backend('cpu')
