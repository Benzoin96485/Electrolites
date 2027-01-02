"""Fixed-origin sum rules and identification of a missing gradient term."""
import pytest

from benchmarks import gfn_field_forces as ff
from test_gfn import gfn, require_data
from test_gfn_electric_orca import archive


def verify(key, step, device):
    s = ff.ref.SERIES[key]
    if s.base.spin or s.model == 'alpb':
        require_data()
    x, = ff.evaluate(archive(), key, device, [step])
    assert abs(x['energy']) < 8.e-8
    assert x['residual'] < 1.e-10
    assert x['crosscheck'] < 2.e-12
    assert max(x[k] for k in ('sum_full', 'sum_native', 'sum_omit')) < 2.e-11
    assert x['max_omit'] < 8.e-8
    assert min(x[k] for k in ('max_full', 'max_zero', 'max_monopole')) > 2.e-6
    if key in ff.ref.SCANS and step == 'y+1':
        assert abs(x['full']-x['scan']) < 6.e-8
        assert abs(x['native']-x['scan']) > 2.e-4
    if s.name == 'cuhp' and step == 'z-2':
        a, b, c = x['curvature']
        assert a <= b < -2.e-4 and c > .5
        assert x['trial'] < -1.e-13


@pytest.mark.parametrize('key', ff.ref.SCANS)
def test_independent_energy_derivative(gfn, key):
    verify(key, 'y+1', 'cpu')


@pytest.mark.parametrize('key, step', [
    ('GFN2/formate/cpcm/300', 'lab'),
    ('GFN1/ammonium/iefpcm/300', 'x-2'),
    ('spGFN2/cuhp/gas/300/fine', 'z-2'),
    ('spGFN2/cuhp/gas/300', 'z-2'),
    ('spGFN1/fecl2/alpb/5000', 'x-2'),
])
def test_gradient_partition(gfn, key, step):
    verify(key, step, 'cpu')
