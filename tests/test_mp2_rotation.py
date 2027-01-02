"""MP2 rotor response from mixed energies, independent shielding and rigid motion."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks import mp2_rotation_orca as native
from benchmarks.mp2_rotation import MODELS, check, ri, rot, system
from electrolites import magnetizability as hf
from electrolites import mp2_magnetic


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('label,frozen', [('water', 1), ('water', 0),
                                          ('peroxide', 2), ('cart', 0)])
def test_mixed_energies(label, model, gauge, frozen):
    row = check(model, label, frozen, gauge)
    assert row['spin_scf'] < 2.e-6
    assert row['spin_corr'] < 3.e-8
    assert row['rotor_scf'] < 1.e-7
    assert row['rotor_corr'] < 1.e-8
    if label != 'cart':
        assert row['swapped'] > .04


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('label,frozen', [('water', 1), ('peroxide', 2), ('cart', 0)])
def test_independent_shielding(gauge, label, frozen):
    mf = ri.solve(system(label), method='exact')
    kw = dict(frozen=frozen, auxbasis=ri.PAIR, c_os=1.2, c_ss=1/3)
    atoms = [1, 0]
    a = rot.spin_rotation(mf, gauge=gauge, atoms=atoms, **kw)
    assert a['atoms'] == atoms
    for k, i in enumerate(atoms):
        origin = 'giao' if gauge == 'london' else mf.mol.atom_coord(i)
        y = mp2_magnetic.shielding(mf, [i], origin=origin, tol=1.e-12, **kw)
        for key, ref in [('shielding', 'total'), ('shielding_scf', 'scf'),
                         ('shielding_corr', 'corr')]:
            assert_allclose(a[key][k].T, y[ref][0], atol=2.e-7, rtol=0)


@pytest.mark.parametrize('fn', ['spin_rotation', 'rotational_g'])
@pytest.mark.parametrize('label', ['cart', 'peroxide'])
def test_uncorrelated_limit(fn, label):
    mf = ri.solve(system(label), method='exact')
    a = getattr(rot, fn)(mf, c_os=0., c_ss=0.)
    y = getattr(hf, fn)(mf, tol=1.e-11)
    for key in ('total', 'electronic', 'nuclear', 'isotropic', 'rotational_constants'):
        assert_allclose(a[key], y[key], atol=3.e-8, rtol=0)
    assert_allclose(a['electronic_corr'], 0., atol=2.e-10)
    if label == 'cart':
        axis = mf.mol.atom_coord(1)-mf.mol.atom_coord(0)
        assert_allclose(a['total'] @ axis, 0., atol=1.e-10)
        assert np.isinf(a['rotational_constants'][0])


@pytest.mark.parametrize('gauge', ['london', 'common'])
@pytest.mark.parametrize('fn', ['spin_rotation', 'rotational_g'])
def test_frame_and_weights(gauge, fn):
    func = getattr(rot, fn)
    m = system('peroxide')
    mf = ri.solve(m, method='jk')
    orth = Rotation.from_rotvec([.65, -.21, .79]).as_matrix()
    orth[0] *= -1
    other = m.set_geom_(m.atom_coords() @ orth+[.8, .21, 1.75], unit='Bohr', inplace=False)
    kw = dict(gauge=gauge, frozen=2, auxbasis=ri.PAIR, mass=[1., 2., 17., 16.])
    scale = dict(c_os=1.2, c_ss=1/3)
    a = func(mf, **scale, **kw)
    b = func(ri.solve(other, method='jk'), **scale, **kw)
    for key in ('total', 'electronic', 'nuclear', 'electronic_scf', 'electronic_corr'):
        assert_allclose(b[key], orth.T @ a[key] @ orth, atol=3.e-8, rtol=0)
    os, ss = (func(mf, c_os=i, c_ss=1.-i, **kw) for i in (1., 0.))
    assert_allclose(a['electronic_corr'], 1.2*os['electronic_corr']+ss['electronic_corr']/3,
                    atol=3.e-9, rtol=0)
    assert_allclose(a['total'], a['nuclear']+a['electronic_scf']+a['electronic_corr'],
                    atol=1.e-12, rtol=0)


def test_error_and_isotopes():
    mf = ri.solve(system('water'), method='exact')
    for atoms in ([], [-1], [3], [1.5], [False]):
        with pytest.raises(ValueError, match='indices'):
            rot.spin_rotation(mf, atoms=atoms)
    with pytest.raises(ValueError, match='gauge'):
        rot.spin_rotation(mf, gauge='fixed')
    with pytest.raises(ValueError, match='mass'):
        rot.rotational_g(mf, mass=[1.])
    with mf.mol.with_common_orig([.2, 1., 1.5]):
        original = mf.mol._env.copy()
        a = rot.spin_rotation(mf, atoms=[1], g_factors={1: 1.})
        assert np.array_equal(original, mf.mol._env)
    b = rot.spin_rotation(mf, atoms=[1], g_factors={'H': -.75})
    assert_allclose(b['shielding'], a['shielding'], atol=1.e-10, rtol=0)
    assert_allclose(b['total'], -.75*a['total'], atol=1.e-10, rtol=0)


def test_native_spin_rotation():
    data = json.loads(native.DATA.read_text())
    assert len(data) == 10
    for key in ('mp2', 'all'):
        assert not data[key]['normal'] and data[key]['diagnostic'] == native.REJECT
    for key, row in native.compare(data).items():
        assert row['energy'] < 2.e-9
        assert max(row['shielding'], row['scf'], row['nuclear']) < .00051
        assert max(row['isotropic'], row['transposed']) < .00051
        assert row['electronic'] > (10. if key.startswith('hf') else 13.)


def test_native_moment_order():
    from benchmarks.mp2_rotation import AXIS, SPIN

    data = json.loads(native.DATA.read_text())
    native_c = -np.array(data['jk']['MP2']['electronic'][1])
    row = check('ri', 'native', 1, 'london')
    assert abs(row['analytic_khz']-row['numerical_khz']) < 2.e-5
    assert abs(row['transposed_khz']-SPIN @ native_c @ AXIS) < 1.e-3
    assert abs(row['transposed_khz']-row['numerical_khz']) > 4.
