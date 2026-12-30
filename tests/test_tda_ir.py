"""Analytic mixed TDA derivatives, normal modes and state-specific checks."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.data import nist
from pyscf.dft import libxc

from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_ir import benchmark, orca
from benchmarks.tda_ir_orca import all_inputs, archive, report
from benchmarks.tda_response import ORIGIN, reference
from benchmarks.triplet_cpcm import solve
from electrolites import multipole, tda_hessian, tda_response, vibrations


def test_three_orca_paths_and_frequency_controls():
    rows = archive()
    decks = dict(all_inputs())
    assert rows.keys() == decks.keys() and len(rows) == 75
    for r in report(rows):
        name = r['case']
        if name.startswith('water'):
            d = r['compared_to_ground']
            assert d.get('freq', 0.) == 0 and d['num1'] < .25*d['num0'] < 2.e-7
            assert r['mixed'] > 6
            continue
        assert r['overlap'] > .99998 and r['gap'] > .034
        d = r['derivatives']
        assert d['freq'] == d['ground']
        assert abs(d['num1']-d['freq']) < 1.e-8
        assert len(set(r['intensity'].values())) == 1
        for v in r['mixed'][-2:]:
            assert abs(v['dipole']-v['gradient']) < 1.e-7
            assert abs(v['dipole']-v['energy']) < 2.e-6
            assert abs(v['scf']-d['ground']) < 1.e-8
            assert abs(v['dipole']-d['ground']) > .17
        for flag in ('keep', 'upop'):
            for freq in ('freq', 'num1'):
                np.testing.assert_allclose(rows[f'{name}-{flag}-{freq}']['derivatives'],
                                           rows[f'{name}-{freq}']['derivatives'], atol=1.e-9)


def test_state_specific_dipole_derivatives():
    rows = archive()
    checks = list(orca())
    assert len(checks) == 5
    for r in checks:
        if r['case'].startswith('water'):
            assert r['delta'][-1] < 5.e-5 and r['numfreq'] > 6
        else:
            ref = rows[r['case']+'-num1']
            assert r['gradient'] < 1.e-7
            assert abs(r['frequency']-ref['frequency']) < .03
            assert max(map(abs, r['delta'].values())) < 1.e-6
            assert abs(r['numfreq']) > .17
            target = 474.46 if r['case'] == 'lih-s1' else 6.19
            assert abs(r['intensity']-target) < .01


@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-t1-eq', False), ('hf-s1-opt', True),
    ('lda-s1-vac', False), ('pbe-s1-eq', False), ('pbe0-t1-opt', True),
    ('cam-s1-opt', False), ('tpss-s1-opt', False), ('tpssh-t1-vac', False)])
def test_mixed_response(case, point):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    row = benchmark(case, point=point)
    assert row['overlap'] > .999 and row['solves'] == 8
    assert row['moment_residual'] < 2.e-9
    assert row['moment'][-1] < 2.e-7 and row['force'][-1] < 2.e-7
    if 'cpcm' in row:
        assert row['cpcm']['equilibrium'] is case.endswith('eq')
        assert (row['cpcm']['solute_potential'] == 'point') is point


def test_combined_batch_and_rigid_motion(monkeypatch):
    build, state = reference('hf-s2-vac')
    td = build()
    h = tda_hessian.analyze(td, state)
    a = tda_response.analyze(td, state, origin=ORIGIN)
    original = tda_hessian._orbitals
    sizes = []

    def observe(mf, o, v, eo, ev, s1, f1, *args):
        sizes.append((len(s1), len(f1)))
        return original(mf, o, v, eo, ev, s1, f1, *args)

    monkeypatch.setattr(tda_hessian, '_orbitals', observe)
    r = tda_response.vibrational(td, state, origin=ORIGIN)
    assert sizes == [(12, 12)] and r['workspace_mb'] > h['workspace_mb']
    for key in ('gradient', 'hessian'):
        np.testing.assert_allclose(r[key], h[key], atol=1.e-10, rtol=0.)
    for key in ('dipole', 'dipole_dipole'):
        np.testing.assert_allclose(r[key], a[key], atol=1.e-10, rtol=0.)
    apt = r['dipole_derivative']
    np.testing.assert_allclose(apt.sum(axis=0), 0., atol=1.e-9)
    for axis in np.eye(3):
        u = np.cross(axis, td.mol.atom_coords()-ORIGIN)
        value = np.einsum('ai,aij->j', u, apt)
        np.testing.assert_allclose(value, np.cross(axis, r['dipole']), atol=1.e-9, rtol=0.)


def test_charged_translation_and_origin():
    mol = gto.M(atom='He 0 0 0; H .2 -.3 1.', basis='sto-3g', charge=1, verbose=0)
    td = solve(mol, singlet=False, tda=True, eps=None)
    a = tda_response.vibrational(td)
    b = tda_response.vibrational(td, origin=ORIGIN)
    assert np.isinf(a['separation']) and a['spin'] == 'triplet'
    np.testing.assert_allclose(a['dipole_derivative'].sum(axis=0), np.eye(3), atol=1.e-10)
    np.testing.assert_allclose(b['dipole'], a['dipole']-ORIGIN, atol=1.e-10)
    for key in ('dipole_derivative', 'ir_intensity', 'dipole_dipole'):
        np.testing.assert_allclose(a[key], b[key], atol=1.e-10)


def test_normalization_and_omitted_modes():
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.8', basis='sto-3g', verbose=0)
    direction = np.array([0., 0., -1., 0., 0., 1.])
    h = .02*np.outer(direction, direction)
    apt = np.outer(direction, [0., 0., 1.]).reshape(2, 3, 3)
    for mass in (np.array([7., 1.]), np.array([7., 2.])):
        r = vibrations.ir_modes(mol, h, apt, mass=mass)
        inverse = sum(1/mass)
        scale = np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU)
        np.testing.assert_allclose(r['ir_intensity'], [inverse*scale], rtol=1.e-12)
        assert r['mode_index'].tolist() == [0]
        for sign, cutoff in ((1, 2*r['frequency'][0]), (-1, 0.)):
            q = vibrations.ir_modes(mol, sign*h, apt, mass=mass, cutoff=cutoff)
            np.testing.assert_allclose(q['all_frequencies'], sign*r['frequency'])
            assert not len(q['ir_intensity']) and q['polar'].shape == (0, 3)
    with pytest.raises(ValueError, match='tensors'):
        vibrations.ir_modes(mol, h, apt[:, :, 0])
    for kw in (dict(cutoff=-1), dict(cutoff=True), dict(mass=[7., 0.]), dict(mass=[1.])):
        with pytest.raises(ValueError):
            vibrations.ir_modes(mol, h, apt, **kw)


def test_guards():
    build, state = reference('hf-s1-vac')
    td = build()
    with pytest.raises(ValueError, match='isolated'):
        tda_response.vibrational(td, state, min_gap=1.)
    with pytest.raises(ValueError, match='origin'):
        tda_response.vibrational(td, state, origin=[1., 0.])
    with pytest.raises(MemoryError, match='max_memory'):
        tda_response.vibrational(td, state, max_memory=.001)
    mf = td._scf
    td._scf = multipole.with_field(mf, efield=ORIGIN)
    with pytest.raises(NotImplementedError, match='field-free'):
        tda_response.vibrational(td)
    td._scf = mf
    mf.get_hcore = lambda *args: np.eye(mf.mol.nao)
    with pytest.raises(NotImplementedError, match='custom core'):
        tda_response.vibrational(td)
