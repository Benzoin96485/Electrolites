"""Electronic state, orbital stability and mirror controls for aqueous high-spin Fe(II)."""
import json

import numpy as np
import pytest

from benchmarks import mossbauer_chloride as cl
from electrolites import mossbauer as mb


def test_trajectories():
    cases = json.loads(cl.DATA.read_text())
    assert set(cases) == {f'{m}-{b}' for m, b in cl.CASES}
    for name, row in cases.items():
        ref = row['orca']
        assert ref['version'] == '7.0.0' and ref['eps'] == 80.151
        w = ref['stability_min']
        assert w[-1] > 0 and ref['dEQ_mm_s'] > 0
        if name == 'BP86-tz':
            assert len(w) == 1
        else:
            assert len(w) == 2 and w[0] < 0
        t, energy, gap = np.array(row['path']['path']).T
        np.testing.assert_allclose(t, [-.05, 0., .05, .5, .95, 1., 1.05])
        assert np.all(energy[[0, 2]] < energy[1]-1.e-7)
        assert np.all(energy[[4, 6]] > energy[5]+3.e-7)
        assert energy[5] < energy[1]-4.e-5 and gap[1] < 0 < gap[5]
        for side in ('cpu', 'gpu'):
            result = row[side]
            assert result['stable'] and result['status'] == 'converged'
            assert min(result['eigenvalues']) > .0049
            assert len(result['residuals']) == 3 and max(result['residuals']) < .001
            assert result['gradient_norm'] < 1.e-6
            before, after = result['before'], result['after']
            assert before['dEQ_mm_s'] < 0 < after['dEQ_mm_s']
            drop = 1.e6*(before['energy_Eh']-after['energy_Eh'])
            assert 40 < drop < 205
            assert abs(after['rho0']-ref['rho0']) < .00025
            if name == 'BP86-tz':
                assert drop == pytest.approx(176.303, abs=.001)
                assert abs(before['rho0']-ref['rho0']) > .0092
                assert abs(after['rho0']-ref['rho0']) < .000115
            for site in (before, after):
                q = mb.quadrupole(site['V'])
                assert abs(q['dEQ_mm_s']-site['dEQ_mm_s']) < 1.e-10


def test_mirror_related_solutions():
    data = json.loads(cl.DATA.read_text())
    for name, r in data.items():
        b = r['branches']['cpu']
        energy, tensor = cl.mirror_gap(b['original'])
        assert 1. < abs(energy) < 1.48 and tensor < .002
        energy, tensor = cl.mirror_gap(b['symmetric'])
        assert abs(energy) < 1.3e-5 and tensor < 7.1e-5
        a, z = b['original']
        assert a['V'][0][2]*z['V'][0][2] < 0
        assert abs(np.subtract(*cl.oriented(b['original']))) > .18
        for site in (a, z):
            np.testing.assert_allclose(mb.lines(site['V'])['strength'], [.5, .5], atol=1.e-12)
        chosen = []
        for side in ('cpu', 'gpu'):
            after = r[side]['after']
            i, diff = cl.nearest(b['original'], after)
            chosen.append(i)
            assert diff < .00005
            assert abs(after['energy_Eh']-b['original'][i]['energy_Eh']) < 2.e-10
        if name == 'B3LYP5-tz':
            assert chosen == [0, 1]
            np.testing.assert_allclose(cl.oriented(b['original']), [.34783, .54568], atol=1.e-5)
        else:
            assert chosen[0] == chosen[1]


def test_same_branch_cpu_gpu():
    data = json.loads(cl.DATA.read_text())
    for basis in cl.water.IRON:
        b = data['B3LYP5-'+basis]['branches']
        for geom in ('original', 'symmetric'):
            pair = b['cpu'][geom]
            for i, device in enumerate(b['gpu'][geom]):
                j, diff = cl.nearest(pair, device)
                assert i == j and diff < 2.e-5
                for field, tol in [('energy_Eh', 2.e-10), ('rho0', 5.e-7), ('dEQ_mm_s', 3.e-6)]:
                    assert abs(device[field]-pair[i][field]) < tol
            np.testing.assert_allclose(cl.oriented(pair), cl.oriented(b['gpu'][geom]),
                                       atol=2.e-5, rtol=0)


def test_provenance_checks():
    data = json.loads(cl.DATA.read_text())
    others = {k: r for k, r in data.items() if not k.startswith('B3LYP5')}
    other_refs = {k: r['orca'] for k, r in others.items()}
    paths = {k: r['path'] for k, r in others.items()}
    cpu, gpu = [{k: r[side] for k, r in data.items()} for side in ('cpu', 'gpu')]
    ca, ga = [{k: r['branches'][side] for k, r in data.items() if side in r['branches']}
              for side in ('cpu', 'gpu')]
    assert cl.combine(other_refs, paths, cpu, gpu, ca, ga) == data
    with pytest.raises(ValueError, match='incomplete'):
        cl.combine(other_refs, paths, cpu, gpu, ca, {})
    with pytest.raises(ValueError, match='unresolved'):
        cl.combine(other_refs, paths, cpu, {**gpu, 'BP86-tz': {'stable': False}}, ca, ga)
    with pytest.raises(ValueError, match='starting state'):
        cl.combine(other_refs, paths, cpu, {**gpu, 'BP86-tz': gpu['TPSS-tz']}, ca, ga)
    with pytest.raises(ValueError, match='ORCA stability'):
        cl.combine({**other_refs, 'TPSS-cp': other_refs['BP86-cp']}, paths, cpu, gpu, ca, ga)
    with pytest.raises(ValueError, match='occupied-space path'):
        cl.combine(other_refs, {**paths, 'BP86-tz': paths['TPSS-tz']}, cpu, gpu, ca, ga)
    with pytest.raises(ValueError, match='mirror input'):
        cl.combine(other_refs, paths, cpu, gpu, ca, {**ga, 'B3LYP5-tz': ga['B3LYP5-cp']})
    with pytest.raises(ValueError, match='missing gpu mirror'):
        cl.combine(other_refs, paths, cpu, gpu, ca, {**ga, 'B3LYP5-tz': {}})
