"""Double-hybrid parent, response, spin coefficients and ORCA 7 controls."""
import copy

import numpy as np
import pytest

from benchmarks.dh_td import DATA, compare, molecule, projection_check, response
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
    assert models == set(dh_td.MODELS)
    with pytest.raises(ValueError, match='unknown'):
        dh_td.reference(mol, 'PBE-QIDH')
    with pytest.raises(ValueError, match='unknown'):
        dh_td.reference(mol, 'wB2PLYP')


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
        for values in projection_check(td, a).values():
            assert abs(a['excitation']-values).max() > 1e-4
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
