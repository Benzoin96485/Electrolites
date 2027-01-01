"""Material adjoints retain GFN valence cores and the original electronic state."""
import numpy as np
import pytest

from benchmarks import gfn_pv_orca as pv
from electrolites import moist_lpb, moist_nle
from test_gfn import gfn


@pytest.mark.parametrize('level,model,options,steps', [
    (1, 'lpb', dict(kappa=.2), {'eps': .02, 'kappa': .0002}),
    (2, 'lpb', dict(ionic_strength=.3, temperature=305.), {'eps': .02, 'ionic_strength': .0003,
                                                            'temperature': .2}),
    (1, 'nle', dict(eps_inf=1.9, correlation_length=25.),
     {'eps': .02, 'eps_inf': .001, 'correlation_length': .01}),
    (2, 'nle', dict(refractive_index=1.4, correlation_length=20., nle_source='potential'),
     {'refractive_index': .001, 'correlation_length': .01}),
])
def test_valence_parameter_derivatives(gfn, level, model, options, steps):
    mol = pv.molecule(pv.SYSTEMS['formate'])
    kwargs = dict(model='moist-'+model, pressure_options=dict(cavity='CFC-DROP',
                  lebedev_order=17), pv=1., gostshyp=2.)

    def run(eps=25., **params):
        return gfn(mol, level, solvent=eps, moist_options=params, **kwargs).run()

    mf = run(**options)
    medium = mf.with_solvent
    assert medium.mol.nao != mol.nao
    before = mf.make_rdm1()
    original = medium._fields
    module = moist_lpb if model == 'lpb' else moist_nle
    derivatives = module.parameter_derivatives(mf)
    assert medium._fields is original
    assert medium._host is mf.with_pressure.surface
    np.testing.assert_array_equal(before, mf.make_rdm1())
    for key, step in steps.items():
        params = dict(eps=25., **options)
        e = [run(**dict(params, **{key: params[key]+i*step})).e_tot for i in (-2, -1, 1, 2)]
        numerical = np.dot([1., -8., 8., -1.], e)/(12*step)
        assert abs(derivatives[key]-numerical) < 1.e-9
    mf.solvent = 30.
    with pytest.raises(RuntimeError, match='model changed'):
        module.parameter_derivatives(mf)
