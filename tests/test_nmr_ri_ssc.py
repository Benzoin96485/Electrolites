"""RI-J and RI-JK nuclear couplings with fixed Gaussian moments."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import nmr_ri_ssc as bench
from benchmarks.nmr_ri_ssc import AXIS, SPIN, WIDTHS
from electrolites import mp2_ssc, nmr, nuclear_isotopes as ni
from tests.test_ump2_ri_shielding import B2PLYP, FittedEnergy, LDA, RSX, TPSS, solve

TERMS = ('dso', 'pso', 'fc', 'sd', 'fc_sd')
WEIGHTS = dict(enumerate(WIDTHS))


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('cavity', ['vacuum', 'gaussian'])
def test_independent(only, spin, cavity):
    r = bench.check(only, spin, cavity)
    assert max(r[t] for t in TERMS) < 2.e-6
    assert min(abs(r[t+'_value']) for t in ('ab', 'ba', 'fc_sd')) > .05
    assert abs(r['fc_sd_value']-r['ab_value']-r['ba_value']) < 1.e-12


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin,xc', [(1, B2PLYP), (0, RSX), (1, TPSS), (0, LDA),
                                     (1, 'camb3lyp'), (1, 'pbe')])
def test_ks_perturbations(only, spin, xc):
    mf = solve(only, xc, spin)
    ref = FittedEnergy(mf)
    expected = bench.finite_moments(mf.mol, lambda h: ref.density(operator=h))
    x = nmr.spin_spin(mf, [(0, 1)], magnetization=WEIGHTS, tol=1.e-11)['K']
    for t in TERMS:
        assert abs(SPIN @ x[t][0] @ AXIS-expected[t]) < 3.e-6


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('basis', ['sto-3g', '6-31g*'])
@pytest.mark.parametrize('magnetization', ['point', 'charge', WEIGHTS, {1: .8}])
def test_closed_shell(only, basis, magnetization):
    mf = solve(only, spin=0, basis=basis, nucmod={1: 'gaussian'})
    kw = dict(pairs=[(2, 0), (0, 1), (1, 2)], g_factors={1: ni.lookup('H', 2)},
              magnetization=magnetization)
    a = nmr.spin_spin(mf, **kw, max_rhs=4)
    b = mp2_ssc.kernel(mf, **kw, auxbasis='def2-svp-ri', frozen=1)
    assert_allclose(a['magnetization_exponents'], b['magnetization_exponents'])
    for t in (*TERMS, 'total'):
        for unit in ('J', 'K'):
            assert_allclose(a[unit][t], b['scf'][unit][t], atol=3.e-6, rtol=1.e-7)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('xc', [None, TPSS])
def test_reciprocity(only, xc):
    mf = solve(only, xc)
    pairs = [(1, 2), (2, 1), (0, 1), (1, 0)]
    kw = dict(magnetization=WEIGHTS, tol=1.e-11)
    x = nmr.spin_spin(mf, pairs, max_rhs=2, **kw)
    assert abs(x['K_iso']['fc_sd']).max() < 1.e-9
    for t in (*TERMS, 'total'):
        assert_allclose(x['K'][t][::2], x['K'][t][1::2].swapaxes(1, 2), atol=1.e-7, rtol=0.)
    for terms in [('fc',), ('sd',), ('dso', 'pso')]:
        y = nmr.spin_spin(mf, pairs[::2], terms=terms, **kw)
        assert set(y['K']) == set(terms) | {'total'}
        for t in terms:
            assert_allclose(x['K'][t][::2], y['K'][t], atol=1.e-8, rtol=0.)


def test_mixed_moments_and_isotopes():
    mf = solve(True)
    pairs = [(0, 1), (2, 1)]
    mixed = nmr.spin_spin(mf, pairs, magnetization={0: 1.2})
    point = nmr.spin_spin(mf, pairs)
    isotope = nmr.spin_spin(mf, pairs, magnetization={0: 1.2}, g_factors={1: -1.5})
    for t in TERMS:
        assert abs(point['K'][t][0]-mixed['K'][t][0]).max() > 1.e-5
        assert_allclose(point['K'][t][1], mixed['K'][t][1], atol=1.e-9)
        assert_allclose(isotope['K'][t], mixed['K'][t], atol=1.e-9)
        assert_allclose(isotope['J'][t], mixed['J'][t]*(-1.5/mixed['g_factors'][1]), atol=1.e-9)


@pytest.mark.parametrize('kwargs', [
    dict(magnetization=-1.), dict(magnetization={3: 2.}), dict(magnetization=True),
    dict(pairs=[(0, True)]), dict(pairs=[(.2, 1)]), dict(g_factors={-1: 1.}),
    dict(g_factors={0: np.inf}), dict(g_factors={1: ni.lookup('C', 13)})])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        nmr.spin_spin(solve(False), **kwargs)
