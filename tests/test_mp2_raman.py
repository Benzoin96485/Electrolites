"""Conventional MP2 electric third derivatives by independent field and nuclear routes."""
from copy import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import mp2_raman as fields, mp2_raman_orca as native, mp2_vcd as demo
from electrolites import mp2_raman as rr, mp2_vcd


@pytest.mark.parametrize('geometry,core', [(demo.WATER, 0), (demo.WATER, 1),
                                           (demo.PEROXIDE, 2), (native.CO, 2)])
def test_independent_fields(geometry, core):
    info = fields.check(demo.reference(geometry), core, .003)
    assert info['mu'] < 1.e-8 and info['alpha'] < 1.e-6
    assert info['beta'] < 1.5e-4 and info['raman'] < 3.e-6
    assert info['translation'] < 1.e-9 and info['permutation'] < 1.e-9


@pytest.mark.parametrize('core', [0, 2])
def test_nuclear_difference_and_modes(core):
    mf = demo.reference(native.CO, basis='6-31g')
    data = rr.kernel(mf, frozen=core, laser_nm=532.)
    ref = mp2_vcd.kernel(mf, frozen=core)
    for key in ('dipole', 'hessian', 'e_corr'):
        assert_allclose(data[key], ref[key], atol=2.e-10, rtol=0)
    assert 'hessian' in data and 'derivative' in data
    assert data['backend'] == 'cpu'
    assert_allclose(data['frequency'], ref['length']['frequency'], atol=2.e-8)
    other = rr.kernel(mf, ref['hessian'], frozen=core, laser_nm=532.)
    assert 'hessian' not in other
    assert np.all(data['stokes'] >= 0.)
    for key in ('tensor', 'activity', 'depolarization', 'stokes'):
        assert_allclose(data[key], other[key], atol=1.e-9)
    x = np.random.default_rng(272).normal(size=(mf.mol.natm, 3))
    x /= np.linalg.norm(x)
    h = .003

    def alpha(k):
        m = mf.mol.set_geom_(mf.mol.atom_coords()+k*h*x, unit='Bohr', inplace=False)
        electric = rr.electric(demo.solve(m), frozen=core)
        assert 'derivative' not in electric
        return electric['alpha']

    approx = (alpha(-2)-8*alpha(-1)+8*alpha(1)-alpha(2))/(12*h)
    assert_allclose(approx, np.einsum('ai,aixy->xy', x, data['derivative']),
                    atol=2.e-7, rtol=0.)


@pytest.mark.parametrize('sign', [-1, 1])
def test_translation_rotation_and_reflection(sign):
    mf = demo.reference(native.CO)
    rot = Rotation.from_rotvec([.41, .61, -.21]).as_matrix()
    rot[1] *= sign
    xyz = mf.mol.atom_coords() @ rot+np.array([1.4, -.31, -.15])
    after = demo.solve(mf.mol.set_geom_(xyz, unit='Bohr', inplace=False))
    a, b = [rr.kernel(m, frozen=2) for m in (mf, after)]
    assert_allclose(b['dipole'], a['dipole'] @ rot, atol=1.e-8)
    assert_allclose(b['alpha'], rot.T @ a['alpha'] @ rot, atol=2.e-8)
    assert_allclose(b['beta'], np.einsum('abc,ax,by,cz->xyz', a['beta'], rot, rot, rot),
                    atol=1.e-7)
    assert_allclose(b['derivative'], np.einsum('iabc,ax,by,cz->ixyz', a['derivative'],
                                               rot, rot, rot), atol=2.e-7)
    for key in ('frequency', 'activity', 'depolarization'):
        assert_allclose(b[key], a[key], atol=2.e-5, rtol=1.e-7)


def test_degenerate_spaces():
    m = demo.reference('C 0 0 0;H 1.2 1.2 1.2;H 1.2 -1.2 -1.2;H -1.2 1.2 -1.2;H -1.2 -1.2 1.2')
    other = copy(m)
    other.mo_coeff = m.mo_coeff.copy()
    n = 0
    for w in np.unique(np.round(m.mo_energy, 7)):
        idx = np.flatnonzero(abs(m.mo_energy-w) < 1.e-7)
        if len(idx) > 1:
            q, _ = np.linalg.qr(np.random.default_rng(20+n).normal(size=(len(idx), len(idx))))
            other.mo_coeff[:, idx] = m.mo_coeff[:, idx] @ q
            n += 1
        else:
            other.mo_coeff[:, idx] *= -1.
    assert n >= 2
    a, b = [rr.tensors(obj, frozen=1) for obj in (m, other)]
    for key in ('dipole', 'alpha', 'beta', 'derivative'):
        assert_allclose(b[key], a[key], atol=1.e-8, rtol=0.)


def test_inversion_and_mass():
    m = demo.reference('H 0 0 -.7;H 0 0 .7', basis='6-31g')
    r = rr.kernel(m)
    assert_allclose(r['beta'], 0., atol=1.e-8)
    assert len(r['activity']) == 1 and r['activity'][0] > .1
    heavy = rr.kernel(m, r['hessian'], mass=[2., 2.])
    assert_allclose(heavy['activity']/r['activity'],
                    (heavy['frequency']/r['frequency'])**2, atol=1.e-9)


def test_charged_origin_and_restore():
    m = gto.M(atom='He 0 0 0; H .92 .2 -.1', charge=1, basis='6-31g', verbose=0)
    ref = demo.solve(m)
    delta = np.array([.6, 1.4, -1.2])
    with m.with_common_orig(delta):
        env = m._env.copy()
        a = rr.tensors(ref)
        assert np.array_equal(m._env, env)
    new = m.set_geom_(m.atom_coords()+delta, unit='Bohr', inplace=False)
    b = rr.tensors(demo.solve(new))
    assert_allclose(b['dipole'], a['dipole']+delta, atol=1.e-8)
    for key in ('alpha', 'beta', 'derivative'):
        assert_allclose(b[key], a[key], atol=2.e-8, rtol=0.)


def test_limits():
    m = demo.reference()
    with pytest.raises(ValueError, match='frozen'):
        rr.tensors(m, frozen=m.mol.nelectron//2)
    with pytest.raises(ValueError, match='frozen'):
        rr.tensors(m, frozen=True)
    with pytest.raises(NotImplementedError):
        rr.electric(m.density_fit())
    with pytest.raises(NotImplementedError):
        rr.electric(m.to_uhf())
    m.max_memory = .01
    with pytest.raises(MemoryError):
        rr.kernel(m)


def test_native_controls(tmp_path):
    records = json.loads(native.DATA.read_text())
    decks = dict(native.inputs())
    assert {k: d['input'] for k, d in records.items()} == decks
    assert len(records) == 113 and len(decks) == 113
    assert sum(r['normal'] for r in records.values()) == 105
    for k in ('reject-zero', 'reject-field', 'reject-grad'):
        r = records[k]
        assert r['status'] == 0 and not r['normal']
        assert r['diagnostic'] == native.REJECT
        assert r['engrad'] == (k == 'reject-grad')
    for k in ['reverse', *[n for n in records if n.startswith('raman-')]]:
        assert records[k]['diagnostic'] == native.THIRD and records[k]['status'] == 25
    assert records['hf']['normal'] and len(records['hf']['activity']) == 3
    # Even a well-formed gradient and zero status cannot replace the
    # positive termination marker or the required relaxed tensor.
    p = tmp_path/'water'
    p.mkdir()
    (p/'calc.inp').write_text(decks['water'])
    (p/'calc.out').write_text('Program Version 7.0.0\n')
    (p/'status').write_text('0')
    (p/'calc.engrad').write_text('3\n-76.1\n'+'0.0\n'*9)
    with pytest.raises(ValueError, match='failed reference'):
        native.extract(tmp_path)
    with pytest.raises(ValueError, match='incomplete response'):
        native.extract_field(p, 'Method : MP2\nLevel : Unrelaxed density\n', 'water')


@pytest.mark.parametrize('case', list(native.CASES))
def test_native_derivatives(case):
    records = json.loads(native.DATA.read_text())
    error = native.compare_field(records, case)
    assert error['energy'] < 1.e-8 and error['dipole'] < 1.e-7
    assert error['mu_energy'] < 1.e-7
    assert error['alpha_energy'] < 4.e-5
    assert error['alpha_dipole'] < 1.e-5 and error['beta_dipole'] < .002
    assert error['raman_field'] < 6.e-4
    if not native.CASES[case][2]:
        assert error['alpha'] < 1.e-7 and error['beta'] < 3.e-5


@pytest.mark.parametrize('case', ['water', 'peroxide'])
def test_native_raman(case):
    records = json.loads(native.DATA.read_text())
    large, small = native.compare_modes(records, case)
    assert small['frequency'] < .015 and small['derivative'] < 2.e-5
    assert small['derivative'] < .33*large['derivative']
    assert small['activity'] < 1.2e-4 and small['depolarization'] < 1.e-6
    assert large['readback'] < 5.e-6 and small['readback'] < 5.e-6


def test_invalid_modes():
    m = demo.reference(demo.WATER)
    with pytest.raises(ValueError):
        rr.kernel(m, hessian=np.zeros((3, 3)))
    with pytest.raises(ValueError):
        rr.kernel(m, hessian=np.eye(9), laser_nm=-1.)
