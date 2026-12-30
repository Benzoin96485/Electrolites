"""ORCA 7 He dimer control. Uses the recorded data without an ORCA install."""
import json

import pytest

from benchmarks.cim_cc_grad_orca import CUTS, DATA, METHODS, NUM_STEP, STEPS, inputs


@pytest.mark.parametrize('method', METHODS)
def test_dispatch_and_own_energy_derivatives(method):
    archive = json.loads(DATA.read_text())
    assert len(archive) == 6 and sum(len(r['points']) for r in archive) == 62
    rows = {r['cimthresh']: r for r in archive if r['method'] == method}
    assert set(rows) == set(CUTS)
    for cut, row in rows.items():
        generated = dict(inputs(method, cut))
        p = row['points']
        assert generated.keys() == p.keys()
        assert generated['engrad'].replace('! ENGRAD ', '! ') == generated['sp']
        assert generated['z'].replace('%method Z_Tol 1e-11 end\n', '') == generated['tight']
        for key, point in p.items():
            assert point['version'] == '7.0.0'
            assert point['normal'] and point['returncode'] == 0
            assert point['reasonable'] == (key not in ('num', 'numgrad'))
            assert point['engrad_file'] == (key in ('engrad', 'tight', 'z', 'numgrad'))
            assert abs(point['scf_energy_change']) < 1e-12
            assert point['scf_max_density'] < 2e-10
            assert point['scf_rms_density'] < 5e-11
            assert point['scf_error'] < 3e-10
        split = cut == '2.49'
        count = 2 if split else 1
        steps = STEPS if cut == '2.51' else (*STEPS, NUM_STEP)
        for key in ['sp']+[str(sign*h) for h in steps for sign in (1, -1)]:
            d = p[key]
            assert d['subsystems'] == (None if cut == 'off' else count)
            assert d['modules'] == ['CI']*count
            assert d['treatments'] == ['CCSD']*count
            assert d['tolerances'] == [1e-11]*count
            assert d['ao'] == [10//count]*count
            assert d['correlated'] == [4//count]*count
            assert d['virtual'] == [8//count]*count
            if method == 'CCSD':
                assert d['triples'] == ['OFF']*count
            else:
                assert d['triples'] == ['ON']*count
                if split:
                    assert d['triples_energy'] == [0., 0.]
                else:
                    assert d['triples_energy'][0] < -5e-7
        # The two extra mixed-module SP controls are excluded from the FD.
        if cut == 'off':
            extra = p['sp_with_autoci']
            assert extra['modules'] == ['CI', 'AUTOCI']
            assert extra['treatments'] == ['CCSD', 'CISD']
            assert abs(extra['final']-p['sp']['final']) > 4e-4

        for key in ('engrad', 'tight', 'z'):
            g = p[key]
            assert g['modules'] == ['AUTOCI'] and g['subsystems'] is None
            assert g['treatments'] == [method] and g['lambda']
            assert g['tolerances'] == [1e-6 if key == 'engrad' else 1e-10]
            assert g['cc_residual'] < g['tolerances'][0]
            assert g['lambda_residual'] < g['tolerances'][0]
            assert g['gradient'] == rows['off']['points'][key]['gradient']
            assert g['final'] == rows['off']['points'][key]['final']
        assert p['tight']['final'] == p['z']['final']
        assert p['tight']['z_residuals'] == p['z']['z_residuals'][:1]
        assert p['tight']['z_residuals'][0] > 8e-7
        assert p['z']['z_residuals'][-1] < 1e-11

        fd = [(p[str(h)]['final']-p[str(-h)]['final'])/(2*h) for h in STEPS]
        assert row['fd_z'] == fd
        ext = (4*fd[1]-fd[0])/3
        assert ext == row['sp_extrapolated_z']
        g = p['z']['gradient'][-1]
        own = row['electrolites']
        assert own['domains'] == count
        assert own['ranks'] == ([[5], [5]] if split else [[8]])
        assert abs(own['z']-own['extrapolated']) < 1e-11
        if split:
            assert 8e-6 < p['z']['final']-p['sp']['final'] < 9e-6
            assert all(5.3e-5 < d-g < 5.5e-5 for d in fd+[ext])
        else:
            assert abs(p['z']['final']-p['sp']['final']) < 2e-12
            assert 2.8e-8 < abs(p['tight']['gradient'][-1]-ext) < 3.3e-8
            assert abs(g-ext) < 2.2e-10
            assert abs(g-own['z']) < 3.1e-11


@pytest.mark.parametrize('method', METHODS)
def test_numerical_dispatch(method):
    rows = {r['cimthresh']: r['points'] for r in json.loads(DATA.read_text()) if r['method'] == method}
    split, full = rows['2.49'], rows['off']
    sp, num = split['num'], split['numgrad']
    assert sp['subsystems'] == 2 and sp['final'] == split['sp']['final']
    assert num['subsystems'] is None and num['final'] == full['sp']['final']
    assert sp['modules'] == ['CI', 'CI'] and num['modules'] == ['CI']
    assert num['triples'] == full['sp']['triples']
    assert num['numerical'] and num['num_step'] == NUM_STEP and num['ndisp'] == 6

    def derivative(points):
        return (points[str(NUM_STEP)]['final']-points[str(-NUM_STEP)]['final'])/(2*NUM_STEP)

    g = num['gradient'][-1]
    assert abs(g-derivative(full)) < 3.5e-11
    assert 5.3e-5 < derivative(split)-g < 5.5e-5
