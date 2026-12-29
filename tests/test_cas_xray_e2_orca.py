"""Archived ORCA 7 controls and diagnostics for the SOC Q2 columns."""
import json

import numpy as np
import pytest
from pyscf.data.nist import HARTREE2EV

from benchmarks import cas_xray_e2 as bench
from electrolites import cas_xray as cx


@pytest.fixture(scope='module')
def archive():
    return json.loads(bench.DATA.read_text())


@pytest.mark.parametrize('name', ['ti4', 'cu'])
def test_orca_only_reconstruction(archive, name):
    # Use only the printed spin-free strengths, level splittings, and
    # coefficients of nominally equivalent CI bases in the ORCA archive.
    results = [bench.projection(name, run) for run in archive[name]['runs'].values()
               if 'atomic' in run]
    assert len(results) == (3 if name == 'ti4' else 4)
    for errors in results:
        assert errors['length'] < 6.e-12
        assert errors['velocity_real_only'] < 7.e-12
        assert errors['velocity'] > 1.e-7


@pytest.mark.parametrize('name,step', [('ti4', 'xas_coeff'), ('cu', 'xas_cas_coeff')])
def test_spin_free_reference_as_soc_sum_rule(archive, name, step):
    case = archive[name]
    ref = case['runs'][step]['atomic']
    m = bench.manifold(name, case, step)
    r = cx.couple(m, quadrupole=True, velocity=True, density='all')
    for j, (gauge, power) in enumerate((('length', 3), ('velocity', 1))):
        values = r['f_quadrupole_'+gauge+'_unweighted']
        scale = (ref['spin_free_ev']/HARTREE2EV/r['energy'])**power
        n = len(r['populations'])
        reduced = (values*scale).reshape(n, -1).sum(axis=1)
        np.testing.assert_allclose(reduced, ref['spin_free_q2'][j]*(5 if name == 'ti4' else 1),
                                   rtol=2.e-6, atol=0.)


@pytest.mark.parametrize('step', ['xas_zero', 'xas_offset', 'xes_mos'])
def test_ionized_and_origin_controls(archive, step):
    out = bench.compare('ti', archive['ti'], step)
    assert out['level_cm'] < .02
    assert out['length']['peak'] > 1.e-6
    assert out['length']['max_error'] < 6.e-11
    if step == 'xes_mos':
        assert out['velocity']['max_error'] < 7.e-11


def test_k_alpha_and_dipole_path_control(archive):
    out = bench.compare('mno4', archive['mno4'], 'xas_mos')
    assert out['level_cm'] < .02
    assert out['length']['max_error'] < 6.e-11
    maps = out['rixs']
    assert (maps['n_intermediate'], maps['n_final']) == (20, 60)
    assert maps['path_error'] < 1.e-6
    for key in ('fixed', 'powder', 'integrated'):
        p = maps[key]
        assert p['E2_E1'] > .01*p['E1'] and p['electric'] > p['E1']
    assert abs(maps['powder']['electric']-.007854876) < 1.e-8
