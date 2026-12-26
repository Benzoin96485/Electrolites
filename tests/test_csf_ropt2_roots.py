"""A real change of reference weights with gapped, continuous CISD states."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.csf_ropt2 import reference
from benchmarks.csf_ropt2_roots import DATA, fourth_order, overlap, point
from electrolites import csf_ropt2 as pt

HCN = json.loads(DATA.read_text())


@pytest.mark.parametrize('args', [
    {'cisd_root': -1}, {'cisd_root': True}, {'cisd_root': 1.2}, {'cisd_root': 15},
    {'cisd_root': 0, 'internal': 'cepa0'}, {'cisd_root': 4, 'cisd_fallback': 'lowest'}])
def test_invalid_root_index(args):
    mf, ref, kw = reference(HCN, 't400')
    with pytest.raises(ValueError, match='cisd_root'):
        pt.kernel(mf, ref, **kw, **args)


def test_explicit_root_must_be_isolated():
    active = pt._Active(np.zeros((3, 3)), np.zeros((3,)*4), '++-')
    for root in (0, 1):
        with pytest.raises(ValueError, match='degenerate'):
            active.internal(1.e-10, .0, 'error', root=root)


def test_weight_switch_and_threshold():
    center, minus, plus = (point(HCN, key) for key in ('t464', 't464m', 't464p'))
    assert [p['maximum'] for p in (center, minus, plus)] == [0, 4, 0]
    assert [p['selected'] for p in (center, minus, plus)] == [4, 4, 0]
    for side in (minus, plus):
        ov = overlap(center, side)
        assert min(ov.diagonal()) > .9996
        assert max(ov[0, 1], ov[1, 0]) < .00013
    # A 0.092 Eh eigenvalue separation coexists with a 0.0003 weight gap.
    assert np.diff(center['shifts'])[0] > .09
    assert 0. < -np.diff(center['weights'])[0] < .0004
    assert (plus['orca']-minus['orca'])/.01 < -9.
    mf, ref, kw = reference(HCN, 't464')
    with pytest.raises(RuntimeError, match='axis z, displacement -0.005.*root'):
        pt.numerical_gradient(mf, ref, order=2, atmlst=[1], cache_jk=True, **kw)
    with pytest.raises(RuntimeError, match='axis z, displacement .*0.005.*weight'):
        pt.numerical_gradient(mf, ref, order=2, atmlst=[1], cache_jk=True, cisd_root=4, **kw)


@pytest.fixture(scope='module')
def derivatives():
    return fourth_order(HCN)


@pytest.mark.parametrize('root,index', [(0, 0), (4, 1)])
def test_fixed_root_gradient(root, index, derivatives):
    mf, ref, kw = reference(HCN, 't400')
    default = pt.kernel(mf, ref, **kw)
    assert default['cisd_root'] == 0 and not default['cisd_fixed']
    fixed = pt.numerical_gradient(mf, ref, order=4, step=.0025, atmlst=[1], return_info=True,
                                  cache_jk=True, cisd_root=root, projector='sparse', **kw)
    assert fixed['center']['cisd_fixed']
    assert all(s['root'] == root and abs(s['state_overlap']) > .9996 for s in fixed['samples'])
    assert {s['max_weight_root'] for s in fixed['samples']} == {0, 4}
    # Independent direct-spin1 Hamiltonians, including the quintet.
    second, fourth = derivatives
    assert abs(second[2, index]-fixed['second_order_gradient'][0, 2]) < 3.e-8
    assert abs(fourth[2, index]-fixed['gradient'][0, 2]) < 3.e-8
    assert abs(fourth[1, index]-fixed['gradient'][0, 2]) < 1.e-6
    if root == 4:
        assert fixed['center']['cisd_weight'] < default['cisd_weight']
        assert abs(fixed['center']['e_tot']-HCN['cases']['t400']['e_tot']) < 1.e-9


@pytest.mark.parametrize('key,root', [('exactd', 0), ('rid', 4), ('rifcd', 4)])
def test_cisd_density_uses_requested_root(key, root):
    mf, ref, kw = reference(HCN, key)
    data = point(HCN, key)
    assert data['selected'] == root == data['maximum']
    assert kw['cisd_density']
    result = pt.kernel(mf, ref, cisd_root=np.int64(root), projector='sparse', **kw)
    assert abs(result['e_tot']-data['orca']) < 1.e-9
    assert_allclose(abs(np.vdot(data['states'][root//4], result['cisd_ci'])),
                    1., atol=1.e-10, rtol=0.)
    # Reject substitution of a different qualifying root.
    with pytest.raises(ValueError, match='weight'):
        pt.kernel(mf, ref, cisd_root=4-root, **kw)
    kw['cisd_thresh'] = .4
    other = pt.kernel(mf, ref, cisd_root=4-root, **kw)
    assert abs(other['e_ext']-result['e_ext']) > .009
    assert abs(np.vdot(result['cisd_ci'], other['cisd_ci'])) < 1.e-10
