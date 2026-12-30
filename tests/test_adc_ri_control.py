"""Small, offline, adversarial controls of the independent RI-ADC audit."""
from copy import deepcopy

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import adc_ri_control as ctrl
from benchmarks import adc_ri_orca as orca
from benchmarks.adc_df import restricted_reference
from benchmarks.triplet_grad import _polish


@pytest.fixture(scope='module')
def cases():
    return orca.archive()


def test_archived_cases(cases):
    assert orca.audit(cases) == dict(count=104, normal=75, zero_exit_abort=21, charged_abort=8)
    assert len(dict(orca.inputs())) == len(list(orca.inputs())) == 104
    # Repeated all-electron water input from the original 12 probes.
    for k in ('tight', 'default'):
        x, y = cases['v1/'+k], cases['adc_orca7/ee_'+k]
        assert x['input'] == y['input']
        np.testing.assert_allclose(ctrl.omega(x), ctrl.omega(y), atol=1.e-10, rtol=0)


def test_rotations_thresholds_and_bases(cases):
    def diff(k):
        return ctrl._max(ctrl.omega(cases['v1/'+k])-ctrl.omega(cases['v1/tight']))
    assert max(diff(k) for k in ('mix', 'perm', 'swap', 'scf13', 'strict', 'scfstol')) < 3.e-11
    assert diff('scfdtol') > 5.e-6
    assert cases['v1/scfdtol']['threshold'] == 1.e-5
    assert cases['v1/scfstol']['threshold'] == 1.e-8
    assert cases['li/ao']['reference']-cases['li/auto']['reference'] > 6.e-4
    for left, right in [('auto', 'aux'), ('ao', 'both')]:
        a, b = cases['li/'+left], cases['li/'+right]
        assert a['li_d'] == b['li_d']
        np.testing.assert_allclose(ctrl.omega(a), ctrl.omega(b), atol=1.e-10, rtol=0)


@pytest.mark.parametrize('key', ['heM/exp-00', 'heM/opts-02', 'adc_orca7/ip_tight',
                                 'adc_orca7/ea_right'])
def test_fatal_mdci_excluded(cases, key):
    with pytest.raises(ValueError, match='incomplete'):
        ctrl.omega(cases[key])
    broken = deepcopy(cases)
    broken[key]['ev'] = [0.]
    with pytest.raises(ValueError, match='incomplete'):
        orca.audit(broken)


@pytest.mark.parametrize('field', ['input', 'exit', 'converged', 'mdci_error', 'final',
                                   'ev', 'rhs', 'total', 'sector', 'singles'])
def test_detect_corruption(cases, field):
    key = 'v1/tight'
    row = dict(cases[key])
    row[field] = ([0.] if isinstance(row[field], list) else
                  'none' if isinstance(row[field], str) else not row[field])
    with pytest.raises(ValueError):
        orca.audit({**cases, key: row})


def test_independent_helium_and_direction(cases):
    records = list(ctrl.helium(cases))
    assert len(records) == 28
    for row in records:
        assert abs(row['reference']) < 7.e-12
        assert abs(row['mp2']) < 5.e-13
        assert ctrl._max(row['residual']) < 2.e-9
    for row in records[:3]:
        assert row['delta'] == 0 and ctrl._max(row['shift']) < 2.e-12
    triples = [row for row in records if row['case'].startswith('heS/')]
    assert max(ctrl._max(r['shift']) for r in triples) > 1.4e-6
    ratios = [r['amplitudes'] for r in triples if r['amplitudes']]
    assert len(ratios) == 4
    for ratio in ratios:
        assert abs(ratio['ordered']) < 6.e-7
        assert abs(ratio['symmetric']) > 8.e-6
        assert abs(ratio['transpose']) > 1.7e-5
    second = next(r for r in records if r['case'] == 'heM/opts-03')
    assert second['roots'] == [0, 2]
    assert second['weights'][1] < .02 and second['weights'][2] > .98


@pytest.mark.parametrize('exp', [orca.TRIPLES[0], orca.TRIPLES[1], orca.TRIPLES[11]])
def test_physical_singlets_against_pyscf(exp):
    ref, corr, matrix, delta = ctrl.two_electron(exp)
    np.testing.assert_allclose(matrix, matrix.T, atol=1.e-14)
    np.testing.assert_allclose(delta, -delta.T, atol=1.e-14)
    gto_s = [[0, [x, 1.]] for x in exp]
    m = gto.M(atom='He 0 0 0', basis=gto_s, verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12)
    _polish(mf)
    adc, _ = restricted_reference(mf, 'ee', None, nroots=1)
    assert abs(mf.e_tot-ref) < 1.e-11 and abs(adc.e_corr-corr) < 1.e-11
    es = adc._adc_es
    assert abs(es.E[0]-np.linalg.eigvalsh(matrix)[0]) < 1.e-11
    eris = adc.transform_integrals()
    cis, occ, vir, q = ctrl.parts(mf, eris)
    np.testing.assert_allclose(occ, -np.eye(2)*corr, atol=1.e-13)
    np.testing.assert_allclose(vir+q, 0., atol=1.e-13)
    np.testing.assert_allclose(cis+occ, es.get_imds(eris=eris), atol=1.e-13)
    for sign in (1, -1):
        e, *_ = ctrl.roots(es, eris, cis+occ+sign*.5*(q-q.T))
        assert abs(e[0]-np.linalg.eigvals(matrix+sign*delta).real.min()) < 1.e-11


def test_correlation_product_water(cases):
    row = next(ctrl.water(cases))
    assert row['matrix'] < 1.e-12
    assert row['min_cos'] > .999
    assert row['transpose'] < 1.e-11
    assert row['davidson'] < 1.e-9
    assert ctrl._max(row['shift']) > 9.e-6
    assert ctrl._max(row['residual']) < 5.e-9
