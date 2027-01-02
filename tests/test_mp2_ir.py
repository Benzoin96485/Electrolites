"""Energy derivatives, signed mode amplitudes and native MP2 infrared controls."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import mp2_ir as bench
from benchmarks import mp2_ir_orca as native
from electrolites import mp2_hessian, mp2_ir, mp2_vcd


@pytest.mark.parametrize('model', bench.MODELS)
@pytest.mark.parametrize('label,frozen', [('water', 0), ('water', 1), ('LiH', 1), ('cart', 0)])
def test_independent(model, label, frozen):
    r = bench.check(model, label, frozen)
    assert max(r['energy'], r['energy_corr']) < 2.e-7
    errors = ('gradient', 'moment', 'moment_corr', 'translation', 'rotation')
    assert max(r[k] for k in errors) < 1.e-9


@pytest.mark.parametrize('model', bench.MODELS)
def test_hessian_and_additivity(model):
    method, auxbasis, os, ss = bench.MODELS[model]
    m = bench.molecule('water')
    mf = bench.solve(m, method=method)
    opts = dict(frozen=1, auxbasis=auxbasis, c_os=os, c_ss=ss)
    a = mp2_ir.kernel(mf, **opts)
    f = mp2_hessian.kernel(mf, **opts)
    assert_allclose(a['hessian'], f['hessian'], atol=1.e-11)
    assert_allclose(a['gradient'], f['gradient'], atol=1.e-11)
    assert_allclose(a['apt_hf']+a['apt_corr'], a['apt'], atol=1.e-12)
    assert_allclose(a['apt_corr'].sum(axis=0), 0., atol=1.e-10)
    assert_allclose(a['polar_hf']+a['polar_corr'], a['polar'], atol=1.e-12)
    total = a['ir_intensity_hf']+a['ir_intensity_corr']+a['ir_interference']
    assert_allclose(total, a['ir_intensity'], atol=1.e-10)
    assert_allclose(a['apt_charge'].sum(), m.charge, atol=1.e-10)
    assert_allclose(a['polar_by_atom'].sum(axis=1), a['polar'], atol=1.e-12)
    pair = a['ir_intensity_pair']
    assert_allclose(pair, pair.swapaxes(1, 2), atol=1.e-12)
    assert_allclose(pair.sum(axis=2), a['ir_intensity_by_atom'], atol=1.e-10)
    assert_allclose(pair.sum(axis=(1, 2)), a['ir_intensity'], atol=1.e-10)
    assert np.any(pair < 0.)
    mass = (16., 2., 1.)
    h = f['hessian'].transpose(0, 2, 1, 3).reshape(9, 9)
    b = mp2_ir.kernel(mf, h, mass=mass, **opts)
    c = mp2_ir.modes(m, f['hessian'], a['apt'], mass=mass)
    assert 'hessian' not in b
    assert np.max(abs(a['frequency']-b['frequency'])) > 10.
    for key in ('frequency', 'dipole_strength', 'ir_intensity', 'ir_intensity_by_atom'):
        assert_allclose(b[key], c[key], atol=1.e-10)
    dark = mp2_ir.modes(m, h, a['apt'], cutoff=1.e6)
    assert dark['ir_intensity_pair'].shape == (0, m.natm, m.natm)


def test_vcd_energy_and_expectation(monkeypatch):
    m = bench.molecule('water')
    mf = bench.solve(m, method='exact')
    vcd = mp2_vcd.kernel(mf, frozen=1)

    def unused(*args, **kwargs):
        pytest.fail('an IR calculation requested a normalized-state or magnetic response')

    from electrolites._mp2_vcd import _Response
    monkeypatch.setattr(_Response, '_expectation', unused)
    monkeypatch.setattr(_Response, 'overlap', unused)
    solve = _Response._solve

    def electric(self, rhs, odd, *, triplet=False):
        assert not odd and not triplet
        return solve(self, rhs, odd, triplet=triplet)

    monkeypatch.setattr(_Response, '_solve', electric)
    a = mp2_ir.kernel(mf, frozen=1)
    assert_allclose(a['apt'], vcd['apt'], atol=1.e-11)
    assert_allclose(a['dipole'], vcd['dipole'], atol=1.e-11)
    assert_allclose(a['ir_intensity'], vcd['length']['ir_intensity'], atol=1.e-10)
    assert np.max(abs(a['apt']-vcd['apt_expectation'])) > 1.e-4


def test_charged_translation_and_rotation():
    m = bench.molecule('cart')
    shift = np.array([2.5, -.42, .8])
    rot, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    n = m.set_geom_(m.atom_coords() @ rot+shift, unit='Bohr', inplace=False)
    kw = dict(auxbasis='auto', c_os=1.3, c_ss=0.)
    a, b = [mp2_ir.tensors(bench.solve(x, method='jk'), **kw) for x in (m, n)]
    assert_allclose(b['apt'], rot.T @ a['apt'] @ rot, rtol=0., atol=1.e-9)
    assert_allclose(b['dipole'], a['dipole'] @ rot+shift*m.charge, rtol=0., atol=1.e-9)
    assert_allclose(b['apt_charge'], a['apt_charge'], rtol=0., atol=1.e-9)
    assert_allclose(b['apt_charge'].sum(), m.charge, rtol=0., atol=1.e-9)
    assert max(a['rotation_error'], b['rotation_error']) < 1.e-9


def test_dark_mode_keeps_atomic_term():
    from pyscf import gto

    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    h = np.eye(6)
    apt = np.array([np.eye(3), np.eye(3)])
    a = mp2_ir.modes(mol, h, apt)
    assert_allclose(a['ir_intensity'], 0., atol=1.e-24)
    assert a['ir_intensity_pair'][0, 0, 0] > 1.
    assert a['ir_intensity_pair'][0, 0, 1] < -1.
    assert_allclose(a['ir_intensity_by_atom'], 0., atol=1.e-11)


def test_guards():
    mf = bench.solve(bench.molecule('water'), method='jk')
    with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
        mp2_ir.tensors(mf)
    with pytest.raises(ValueError, match='scale factors'):
        mp2_ir.tensors(mf, auxbasis='auto', c_ss=True)
    with pytest.raises(ValueError, match='expected Hessian'):
        mp2_ir.kernel(mf, np.eye(7), auxbasis='auto')
    with pytest.raises(ValueError, match='cutoff'):
        mp2_ir.kernel(mf, np.eye(9), auxbasis='auto', cutoff=-1.)


@pytest.mark.parametrize('model,key', native.CASES)
def test_native(model, key):
    records = json.loads(native.DATA.read_text())[model+'-'+key]
    r = native.compare(records, model, key)
    assert max(r['apt'], r['hf'], r['corr']) < 1.e-7
    assert max(r['translation'], r['rotation']) < 1.e-9
    assert r['intensity'] < 2.e-5
    assert r['unrelaxed'] > .01
    if key == 'water_fc':
        if model in ('scs', 'ri'):
            # The native RI-MP2 RIJK gradient uses a different exchange
            # derivative. Only the independent probe follows that derivative.
            assert r['field'] > 1.e-4
            assert r['field_probe'] < 5.e-8
        else:
            assert r['field'] < 5.e-8
