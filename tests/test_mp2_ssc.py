"""MP2 couplings by explicit energy slopes, HF limits and tensor symmetries."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks import mp2_spin_ssc
from benchmarks import mp2_ssc_orca as native
from benchmarks.mp2_ssc import check, mp2_ssc, nmr, ri, system
from electrolites import nuclear_isotopes as ni


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('label,frozen', [('water', 0), ('water', 1),
                                          ('peroxide', 2), ('cart', 0)])
def test_orbital_energies(model, label, frozen):
    row = check(model, label, frozen)
    assert row['dso_scf'] < 1.e-8
    assert row['dso_corr'] < 1.e-10
    assert row['pso_scf'] < 5.e-6
    assert row['pso_corr'] < 2.e-7
    if label != 'cart':
        assert min(row['dso_transposed'], row['pso_transposed']) > .0005


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os', 'ss'])
@pytest.mark.parametrize('label,frozen', [('water', 0), ('water', 1),
                                          ('peroxide', 2), ('cart', 0)])
def test_collinear_energy_slopes(model, label, frozen):
    row = mp2_spin_ssc.check(model, label, frozen)
    for term in ('fc', 'sd', 'fc_sd'):
        assert row[term+'_scf'] < 1.e-5
        assert row[term+'_corr'] < 4.e-7
    if label == 'water':
        assert abs(row['ab_corr_value']) > .003
        assert abs(row['ba_corr_value']) > .03
        assert row['ab_corr_value']*row['ba_corr_value'] < 0.


@pytest.mark.parametrize('label', ['water', 'peroxide', 'cart'])
def test_hf_limit(label):
    mf = ri.solve(system(label), method='exact')
    a = mp2_ssc.kernel(mf, c_os=0., c_ss=0., nquad=40)
    x = nmr.spin_spin(mf, terms=mp2_ssc.TERMS, tol=1.e-11, nquad=40)
    assert a['pairs'] == x['pairs']
    for k in ('J', 'K', 'K_iso', 'J_iso'):
        for t, v in x[k].items():
            assert_allclose(a[k][t], v, atol=2.e-8, rtol=0)
            assert_allclose(a['corr'][k][t], 0., atol=2.e-9, rtol=0)


def test_frame_scaling_reciprocity():
    m = system('peroxide')
    mf = ri.solve(m, method='jk')
    q = Rotation.from_rotvec([.65, -.21, .79]).as_matrix()
    q[0] *= -1
    other = m.set_geom_(m.atom_coords() @ q+[.8, .21, 1.75], unit='Bohr', inplace=False)
    kw = dict(frozen=2, auxbasis=ri.PAIR, pairs=[(0, 1), (1, 0), (1, 2)], nquad=35)
    scale = dict(c_os=1.2, c_ss=1/3)
    a = mp2_ssc.kernel(mf, **kw, **scale)
    b = mp2_ssc.kernel(ri.solve(other, method='jk'), **kw, **scale)
    assert a['reciprocity_error'] < 1.e-10
    for block in [a, a['scf'], a['corr']]:
        assert_allclose(block['K_iso']['fc_sd'], 0., atol=1.e-10)
        assert_allclose(block['K']['fc_sd'], block['K']['fc_sd'].swapaxes(1, 2),
                        atol=1.e-10, rtol=0)
        terms = [block['K'][k] for k in ('dso', 'pso', 'fc', 'sd', 'fc_sd')]
        assert_allclose(block['K']['total'], sum(terms), atol=1.e-11, rtol=0)
    os, ss = (mp2_ssc.kernel(mf, c_os=i, c_ss=1.-i, **kw) for i in (1., 0.))
    for t, v in a['K'].items():
        assert_allclose(v[0], v[1].T, atol=2.e-9, rtol=0)
        assert_allclose(b['K'][t], q.T @ v @ q, atol=2.e-8, rtol=0)
        assert_allclose(v, a['scf']['K'][t]+a['corr']['K'][t], atol=2.e-12, rtol=0)
        assert_allclose(a['corr']['K'][t],
                        1.2*os['corr']['K'][t]+ss['corr']['K'][t]/3, atol=2.e-9, rtol=0)


def test_isotopes_and_selection():
    mf = ri.solve(system('water'), method='exact')
    pairs = [(0, 1), (1, 2)]
    deuterium = ni.lookup('H', 2)
    with mf.mol.with_common_orig([.2, 1., 1.5]):
        state = mf.mol._env.copy()
        x = mp2_ssc.kernel(mf, pairs, g_factors={1: deuterium, 2: 0.})
        assert np.array_equal(mf.mol._env, state)
    for t in mp2_ssc.TERMS:
        y = mp2_ssc.kernel(mf, pairs, terms=[t], g_factors={1: 1.})
        assert set(y['K']) == {t, 'total'}
        assert_allclose(x['K'][t], y['K']['total'], atol=1.e-12, rtol=0)
        assert_allclose(x['J'][t][0], deuterium.g_N*y['J'][t][0], atol=1.e-12, rtol=0)
        assert_allclose(x['J'][t][1], 0., atol=1.e-12)


def test_invalid():
    mf = ri.solve(system('water'), method='exact')
    for pairs in ([], [(0, 0)], [(-1, 2)], [(3, 2)], [(1.1, 0)], [(False, 1)]):
        with pytest.raises(ValueError):
            mp2_ssc.kernel(mf, pairs)
    for kw in (dict(terms=()), dict(terms=['other']), dict(nquad=0), dict(nquad=True),
               dict(g_factors={1: np.inf}), dict(g_factors={-1: .5}),
               dict(g_factors={0: ni.lookup('H', 2)})):
        with pytest.raises(ValueError):
            mp2_ssc.kernel(mf, **kw)


def test_native():
    data = json.loads(native.DATA.read_text())
    assert len(data) == 10
    assert not data['mp2']['normal'] and data['mp2']['diagnostic'] == native.base.CORE_REJECT
    for row in native.compare(data).values():
        assert row['energy'] < 2.e-9
        assert row['native_change'] == 0.
        assert row['dso'] < 6.e-5
        assert row['pso'] < 5.1e-5
        assert row['dso_corr'] > .017
        assert row['pso_corr'] > 1.3
        assert max(row['fc'], row['sd']) < 5.1e-5
        assert row['fc_sd'] > 17.
        assert row['fc_sd_plus_twice_native'] < 1.02e-4
        assert row['fc_corr'] > 24.
        assert row['sd_corr'] > .83
        assert row['fc_sd_corr'] > .69


def test_native_correction():
    row = check('ri', 'native', 1)
    assert row['dso_corr'] < 1.e-10
    assert row['pso_corr'] < 1.e-6
    assert abs(row['dso_correction']-.007173) < 1.e-6
    assert abs(row['pso_correction']+.88316) < 2.e-6


def test_native_spin_orders():
    row = mp2_spin_ssc.check('ri', 'native', 1, step=.00035)
    data = json.loads(native.DATA.read_text())
    pair = data['jk']['K'][0]
    assert pair['pair'] == [0, 1]
    for key in ('fc', 'sd', 'fc_sd'):
        assert row[key+'_scf'] < 5.e-5
        assert row[key+'_corr'] < 1.e-6
        raw = mp2_spin_ssc.SPIN @ np.asarray(pair[key]) @ mp2_spin_ssc.AXIS
        factor = -.5 if key == 'fc_sd' else 1.
        assert abs(raw-factor*row[key+'_scf_value']) < 2.e-4
    # Individual orders are much larger than their sum.
    assert abs(row['ab_corr_value']+6.29858) < 1.e-5
    assert abs(row['ba_corr_value']-6.17848) < 1.e-5
    assert abs(row['fc_sd_corr_value']+.12010) < 1.e-5
