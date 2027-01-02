"""Independent, spin-resolved controls for moving and field-dependent MP2 densities."""
import json
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import mp2_ri_motion as ri
from benchmarks import mp2_ri_motion_orca as unscaled
from benchmarks import mp2_scaled_motion as bench
from benchmarks import mp2_scaled_motion_orca as native
from benchmarks.mp2_density_motion_orca import FIELD
from benchmarks.spinor_hessian import molecule
from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as mr


@pytest.mark.parametrize('model', native.MODELS)
def test_independent_energy(model):
    method, auxbasis, c_os, c_ss = native.MODELS[model]
    value = ri.energy('water', method, 1, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss)
    for name in ('total', 'correlation'):
        assert value[name]['error'] < 2.e-7


@pytest.mark.parametrize('model', ('scs', 'os', 'ss', 'sos'))
def test_three_center_density_and_mixed(model):
    method, _, c_os, c_ss = native.MODELS[model]
    opts = dict(c_os=c_os, c_ss=c_ss, corr=model in ('ss', 'sos'))
    a = ri.check('water', method, 1, **opts)
    assert max(a[k] for k in ('density', 'alpha', 'electrons', 'residual')) < 1.e-9
    assert max(a['density_derivative'], a['dipole_derivative'], a['raman']) < 2.e-7
    b = bench.mixed('water', method, 1, **opts)
    assert b['raman'] < 2.e-7
    assert b['hyper_raman'] < 5.e-6


def responses(mf, v, opts):
    """Sample all ranks, including moving-plane terms and an oblique field."""
    z = [-.1, .3, .7]
    moving = dict(bond=(0, 1), fractional=True)
    nuclear = md.nuclear(mf, v, **opts)
    p = nuclear.project(z, **moving)
    e = md.electric(mf, z, order=3, **opts)
    a = mr.kernel(mf, z, v, order=2, polarization=FIELD, **opts, **moving)
    values = [nuclear.density, nuclear.derivative, p.dipole]
    for line in (p.derivative, e.reference, e.first, e.second, e.third,
                 a.first.derivative, a.second.derivative):
        values.extend([line.charge, line.density, line.first_moment, line.electrons])
    return np.concatenate([t.ravel() for t in values])


@pytest.mark.parametrize('method,auxbasis', [('exact', None), ('jk', ri.PAIR)])
def test_signed_linearity(method, auxbasis):
    m = molecule('water')
    mf = ri.solve(m, method=method)
    v = ri.direction(m)

    def profile(os, ss, corr=False):
        return responses(mf, v, dict(frozen=1, c_os=os, c_ss=ss, correlation_only=corr,
                                    auxbasis=auxbasis))

    hf = profile(0., 0.)
    os = profile(1., 0., True)
    ss = profile(0., 1., True)
    assert np.max(abs(ss)) > .001
    assert_allclose(profile(1., 1.), hf+os+ss, atol=2.e-10, rtol=1.e-12)
    assert_allclose(profile(Fraction(-61, 100), .37), hf-.61*os+.37*ss, atol=2.e-10, rtol=1.e-12)
    assert_allclose(profile(0., 0., True), 0., atol=2.e-12)


@pytest.mark.parametrize('method,auxbasis', [('exact', None), ('j', ri.PAIR)])
def test_two_electron_same_spin_vanishes(method, auxbasis):
    m = molecule('cart')
    mf = ri.solve(m, method=method)
    opts = dict(auxbasis=auxbasis, c_os=0., c_ss=1., correlation_only=True)
    assert_allclose(responses(mf, ri.direction(m), opts), 0., atol=1.e-11)


def test_invalid_scale():
    mf = ri.solve(molecule('water'), method='exact')
    for k in (np.nan, np.inf, -np.inf, 10**999, True, False, 1.+0.j, '1', None, np.ones(2)):
        with pytest.raises(ValueError, match='scale factors'):
            md.kernel(mf, [.2], c_os=k)
        with pytest.raises(ValueError, match='scale factors'):
            md.electric(mf, [.2], c_ss=k)
        with pytest.raises(ValueError, match='scale factors'):
            mr.kernel(mf, [.2], c_ss=k, auxbasis=ri.PAIR)


def test_native_superposition():
    """OS + SS - one HF part gives the independently run ordinary RI-MP2."""
    data = json.loads(native.DATA.read_text())
    baseline = json.loads(unscaled.DATA.read_text())
    for group in ('motion', 'raman'):
        opposite = data['os-'+group]['water_fc']
        same = data['ss-'+group]['water_fc']
        full = baseline['exact-'+group]['water_fc']
        assert opposite.keys() == same.keys() == full.keys()
        for k, row in full.items():
            for tag in ('scfp', 'pmp2ur', 'pmp2re'):
                value = np.array(opposite[k][tag])+same[k][tag]-row['scfp']
                assert_allclose(value, row[tag], rtol=0., atol=1.e-10)


@pytest.mark.parametrize('method,group,study,key', [
    (method, group, study, key)
    for method, group, study, names in native.cases() for key in names
])
def test_native(method, group, study, key):
    rows = json.loads(native.DATA.read_text())[f'{method}-{group}'][key]
    result = native.compare(key, rows, method, study)
    assert result['residual'] < 1.e-9
    if group == 'motion':
        assert result['static'] < 1.e-9
        assert result['unrelaxed'] > 1.e-3
        assert result['motion']['large'] < 1.e-7
        assert result['first']['large'] < 2.e-8
        assert result['second']['large'] < 3.e-5
        assert result['third']['large'] < .003
    else:
        assert result['first']['large'] < 1.e-6
        assert result['second']['large'] < .001
        assert result['second']['trace'] < 1.e-9
