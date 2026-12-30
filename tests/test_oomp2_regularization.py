"""Native OO controls are kept separate from derivatives of the true energy."""
import json

import numpy as np
import pytest

from benchmarks import oomp2_regularization as b
from electrolites.oomp2 import OOMP2


OBS = json.loads(b.PATH.read_text())
CASES = list(b.cases())


def test_native_controls():
    assert len(CASES) == len(OBS) == 60
    assert {a[0] for a in CASES} == set(OBS)
    for key, name, kind, par, _ in CASES:
        row = OBS[key]
        if key.endswith('-grad'):
            assert row['stopped'] == 'density unavailable'
        else:
            assert 'stopped' not in row
            if name in ('nh2', 'h2o'):
                assert row['disabled'] == key.endswith('-1')
                if row['disabled']:
                    assert abs(row['total']-OBS[key[:-1]+'0']['total']) < 1.e-10
    for name in ('hhp', 'h3pp'):
        for kind in ('bare', 'kappa', 'sigma', 'sigma2'):
            row = OBS[f'{name}-control-{kind}']
            assert abs(row['total']-row['scf']) < 1.e-10
            assert abs(row['number']-1.) < 1.e-12
        small = OBS[f'{name}-extra-0.55']
        assert small['corr'] == 0.
        assert small['total']-small['scf'] > 5.e-7
        assert small['number'] < 1.-1.e-5


@pytest.mark.parametrize('name', ['hhp', 'h3pp'])
@pytest.mark.parametrize('method', ['kappa', 'sigma', 'sigma2'])
def test_one_electron_physical_orbitals(name, method):
    mf = b.scf_reference(name)
    oo = OOMP2(mf, 'def2-svp-ri', **{method: .55}).run()
    assert oo.converged and abs(oo.e_corr) < 1.e-14
    assert abs(oo.e_tot-mf.e_tot) < 1.e-11
    np.testing.assert_allclose(oo.make_rdm1(), mf.make_rdm1(), atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(oo.gradient(), mf.nuc_grad_method().kernel(), atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('key,name,method,par', [
    (key, name, method, par) for key, name, method, par, _ in CASES
    if not key.endswith('-grad') and not OBS[key]['disabled']])
def test_native_stationary_point(key, name, method, par):
    delta = b.compare(name, method, par, OBS[key])
    assert max(abs(delta[k]) for k in ('energy', 'ref')) < 5.e-9
    assert abs(delta['number']) < 5.e-10
    assert abs(delta['spin']) < 5.e-10
    assert delta['dipole'] < 3.e-8
