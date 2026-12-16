"""Double-hybrid parent, response, spin coefficients and ORCA 7 controls."""
import copy

import numpy as np
import pytest

from benchmarks.dh_td import CONTROLS, DATA, JFIT, compare, molecule, projection_check, response
from electrolites import dh_td


def test_models():
    models = set()
    mol = molecule('water-rhf-tda')
    for model, fixture in DATA['cases']['water'].items():
        mf = dh_td.reference(mol, model)
        hf, gga, corr = fixture['parent_coefficients']
        assert mf._numint.hybrid_coeff(mf.xc) == pytest.approx(hf)
        assert f'{gga}*' in mf.xc and f'{corr}*' in mf.xc
        for name in fixture['tda']['excitation']:
            models.add(name)
            assert dh_td.reference(mol, name).xc == mf.xc
    assert models == set(DATA['scaling'])
    assert len(models) == 9
    with pytest.raises(ValueError, match='unknown'):
        dh_td.reference(mol, 'PBE-QIDH')
    with pytest.raises(NotImplementedError, match='LC models'):
        dh_td.reference(mol, 'B2PLYP', jfit=JFIT)


@pytest.mark.parametrize('control', ['nori', 'rijonx'])
def test_lc_models(control):
    data = CONTROLS[control]
    mol = molecule('water-rhf-tda')
    assert len(data['scaling']) == 15
    assert set(dh_td.MODELS) == set(data['scaling']) | set(DATA['scaling'])
    for parent, fixture in data['cases']['water'].items():
        mf = dh_td.reference(mol, parent.lower())
        hf, increment, corr, omega = fixture['parent_coefficients']
        expected = (omega, hf+increment, hf)
        assert mf._numint.rsh_and_hybrid_coeff(mf.xc) == pytest.approx(expected)
        assert mf.xc.split(',')[1].strip().startswith(f'{corr}*')
        if parent.endswith('PP86'):
            assert mf.xc.endswith('*GGA_C_P86')
        result = dict(parent_xc=mf.xc, components=np.eye(4), uncorrected=np.zeros(4),
                      doubles='coulomb' if control == 'rijonx' else 'orca7-nori')
        for name in fixture['tda']['excitation']:
            assert dh_td.reference(mol, name).xc == mf.xc
            b = dh_td.reweight(result, name)
            np.testing.assert_array_equal(b['excitation'], data['scaling'][name])
            np.testing.assert_array_equal(dh_td.reweight(b, parent)['scaling'],
                                          data['scaling'][parent])


@pytest.mark.parametrize('model,tda,singlet', [
    ('B2PLYP', False, True), ('B2PLYP', False, False),
    ('B2GP-PLYP', True, False), ('PBE0-DH', False, True),
    ('PBE-QIDH-ORCA7', True, True),
])
def test_matched_orca(model, tda, singlet):
    mf = dh_td.reference(molecule('water-rhf-tda'), model)
    mf.grids.level = 3
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = response(mf, singlet, tda, False)
    original = td.e.copy()
    a = dh_td.analyze(td, model, auxbasis='def2-svp-ri', block_size=2)
    assert a['backend'] == 'cpu' and a['tda'] == tda
    np.testing.assert_array_equal(td.e, original)
    np.testing.assert_array_equal(a['uncorrected'], original)
    errors = compare('water', a)
    assert errors.pop('parent') < 4e-7
    assert errors.pop('terms', 0.) < 5.5e-6
    assert max(max(values.values()) for values in errors.values()) < 4e-7
    if model == 'B2PLYP':
        # The ORCA full response data distinguish the X+Y convention from
        # both X alone and a Euclidean renormalization of the projection.
        variants = projection_check(td, a)
        for values in variants.values():
            assert abs(a['excitation']-values).max() > 1e-4
        x = dh_td.analyze(td, model, projection='x', auxbasis='def2-svp-ri')
        np.testing.assert_allclose(x['excitation'], variants['x'], atol=1e-12, rtol=0)
        assert x['projection'] == 'x' and a['projection'] == 'x+y'
        with pytest.raises(ValueError, match='projection'):
            dh_td.analyze(td, model, projection='unit_plus')
        with pytest.raises(ValueError, match='LC models'):
            dh_td.analyze(td, model, doubles='orca7-nori')
        scaled = dh_td.reweight(a, 'SCS/SOS-B2PLYP21')
        other = copy.copy(td)
        other.xy = [(-x, -y) for x, y in td.xy]
        b = dh_td.analyze(other, 'SCS/SOS-B2PLYP21', auxbasis='def2-svp-ri')
        np.testing.assert_allclose(b['excitation'], scaled['excitation'], atol=1e-12, rtol=0)
        assert a['model'] == 'B2PLYP'
        with pytest.raises(ValueError, match='different RKS parent'):
            dh_td.reweight(a, 'PBE0-DH')
        with pytest.raises(ValueError, match='RKS parent'):
            dh_td.analyze(td, 'B2GP-PLYP')
        other.xy = [(x, -y) for x, y in td.xy]
        with pytest.raises(ValueError, match='residual'):
            dh_td.analyze(other, model)
        with pytest.raises(ValueError, match='residual'):
            dh_td.analyze(other, model, projection='x')


@pytest.mark.parametrize('model,tda,singlet,control', [
    ('WB2PLYP', False, True, 'nori'), ('WB2GP-PLYP', True, False, 'nori'),
    ('WB88PP86', False, False, 'nori'), ('RSX-0DH', True, True, 'nori'),
    ('RSX-QIDH', False, True, 'rijonx'), ('WPBEPP86', True, False, 'rijonx'),
    ('WB2GP-PLYP', False, False, 'rijonx'),
])
def test_lc_orca(model, tda, singlet, control):
    jfit = JFIT if control == 'rijonx' else None
    mf = dh_td.reference(molecule('water-rhf-tda'), model, jfit=jfit)
    mf.grids.level = 5
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = response(mf, singlet, tda, False)
    opts = dict(auxbasis='def2-svp-ri', doubles='coulomb' if jfit else 'orca7-nori')
    a = dh_td.analyze(td, model, **opts)
    assert a['jfit'] == jfit and a['doubles'] == opts['doubles']
    errors = compare('water', a, control)
    tol = 4.3e-6 if model.startswith('WB') else 3e-7
    assert errors.pop('parent') < tol
    assert errors.pop('terms', 0.) < 5.5e-6
    assert max(v['correction'] for v in errors.values()) < 2.5e-7
    assert max(v['excitation'] for v in errors.values()) < tol
    assert mf.mol.omega == 0
    x = dh_td.analyze(td, model, projection='x', block_size=2, **opts)
    expected = a['excitation'] if tda else projection_check(td, a)['x']
    np.testing.assert_allclose(x['excitation'], expected, atol=1e-12, rtol=0)
    if jfit:
        with pytest.raises(NotImplementedError, match='RI-J'):
            dh_td.analyze(td, model, doubles='orca7-nori')
    elif model == 'WB2GP-PLYP':
        default = dh_td.analyze(td, model, auxbasis='def2-svp-ri')
        np.testing.assert_array_equal(default['scaling'], [.36]*4)
        np.testing.assert_array_equal(a['scaling'], [1.]*4)
        assert np.max(abs(default['components']-a['components'])) > .01
        with pytest.raises(ValueError, match='inconsistent'):
            compare('water', default, 'nori')
        mf.omega = .5
        with pytest.raises(ValueError, match='RKS parent'):
            dh_td.analyze(td, model)
