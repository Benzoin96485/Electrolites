"""Giant-spin reconstruction from coefficients and SOC states."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.spatial.transform import Rotation

from benchmarks import aniso_giant_spin as bench
from electrolites import aniso, aniso_cw_epr as cw, aniso_giant_spin as gs

X, Y, Z = np.eye(3)


def ladder(s):
    m = np.arange(s, -s-1, -1.)
    sp = np.diag(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)), 1)
    return np.diag(m), sp


def test_signed_coefficients_and_independent_quartic():
    s = 10
    x = s*(s+1)
    z, sp = ladder(s)
    az = 35*z**4-(30*x-25)*z**2+(3*x**2-6*x)*np.eye(len(z))
    b = np.linalg.matrix_power(sp, 4)
    h = (1.e-4*az + 7.e-4*(b+b.T)/2 - 4.e-4*(b-b.T)/2j
         - .12*(3*z**2-x*np.eye(len(z))))
    m = gs.from_coefficients(s, {(2, 0): -.12, (4, 0): 1.e-4, (4, 4): 7.e-4,
                                  (4, -4): -4.e-4}, g=2.)
    assert_allclose(m.h0_cm, h, atol=5.e-12)
    assert_allclose(m.truncated(zfs_rank=2).h0_cm,
                    -.12*(3*z**2-x*np.eye(len(z))), atol=5.e-12)
    assert_allclose(m.truncated(zfs_rank=4).h0_cm, h, atol=5.e-12)
    assert_allclose(list(bench.mn12()), [300.927828, 261.847141, 300.933493, 261.855421],
                    atol=1.e-6, rtol=0.)


def test_cubic_moment_drives_triple_quantum_line():
    terms = {(1, 0): 2*Z, (1, 1): 2*X, (1, -1): 2*Y, (3, -3): .2*X, (3, 0): .05*Z}
    a = gs.from_coefficients(1.5, {}, terms)
    z, sp = ladder(1.5)
    b = sp @ sp @ sp
    assert_allclose(a.zeeman[0], sp+sp.T+.2*(b-b.T)/2j)
    assert_allclose(a.zeeman[2], 2*z+.05*(5*z**3-(3*3.75-1)*z))
    assert_allclose(a.g_matrix, 2*np.eye(3), atol=1.e-14)
    linear = a.truncated(moment_rank=1)
    # First-to-last line at Bz > 0. Both z moments are monotone.
    for model, strength in [(a.model(), .6**2), (linear.model(), 0.)]:
        sticks = cw.lines(model, 1., 5., orientation=Z, polarization=X)
        i = (sticks.initial == 0) & (sticks.final == 3)
        assert_allclose(sticks.strength_mu_b2[i], [strength], atol=1.e-15)


def test_rotation_and_gap_bound():
    r = Rotation.from_rotvec([.11, -.23, .27]).as_matrix()
    terms = {(2, 1): .37, (4, -2): -.028, (0, 0): 80}
    g = np.array([[2, 0, .3], [.1, 3, -.02], [.1, 0., -1.]])
    base = gs.from_coefficients(2., terms, g=g)
    lab = gs.from_coefficients(2., terms, g=g, axes=r)
    assert_allclose(lab.g_matrix, r@g, atol=1.e-13)
    b = np.random.default_rng(65).normal(size=(3, 4, 3))
    small = lab.truncated(zfs_rank=2, moment_rank=1)
    bound = lab.gap_error_bound(small, b)
    for loc in np.ndindex(bound.shape):
        full = lab.model().levels(b[loc])
        assert_allclose(base.model().levels(r.T @ b[loc]), full, atol=1.e-12)
        assert np.ptp(full-small.model().levels(b[loc])) <= bound[loc]+1.e-12
    assert_allclose(bound, np.ptp(np.linalg.eigvalsh(lab.h0_cm-small.h0_cm)))
    with pytest.raises(ValueError, match='axes'):
        lab.gap_error_bound(base, b)


def test_pseudospin_reversal_and_phases():
    base = gs.from_coefficients(1.5, {(2, 0): -.143, (2, -2): .25}, g=[1., 2., 3.])
    p = aniso.pseudospin(base.model(), size=4)
    result = gs.from_pseudospin(p)
    assert_allclose(result.g_matrix, p.g_matrix, atol=1.e-13)
    assert_allclose(result.model().levels(X-Y+Z), base.model().levels(X-Y+Z), atol=1.e-12)
    degenerate = replace(p, hamiltonian_cm=np.eye(4)*753+np.diag([0, 0, 0, 1.e-12]))
    assert_allclose(gs.from_pseudospin(degenerate).h0_cm, 0., atol=1.e-12)
    with pytest.raises(ValueError, match='phases'):
        gs.from_pseudospin(replace(p, defined=np.array([True, False, True])))
    with pytest.raises(ValueError, match='reversal'):
        gs.from_pseudospin(replace(p, moment=p.moment+np.eye(4)))


def test_field_crossing_and_exact_cut():
    v = np.zeros((3, 4, 4))
    v[2] = np.diag([1, -1, 3, -3])/aniso.MUB_CM
    b = np.array([0., .4, .5, .6])[:, None]*Z
    with pytest.raises(ValueError, match='degenerate'):
        gs.isolation(aniso.SpinOrbitModel([0, 0, 0, 2], v, v), 0, 2, b)
    for coupling in [0., .32]:
        v[2, 0, 3] = v[2, 3, 0] = coupling/aniso.MUB_CM
        m = aniso.SpinOrbitModel([0, 0, 2, 2], v*0., v)
        z = gs.isolation(m, 0, 2, b)
        assert_allclose(z.gap_cm, [2, .4, 0., -.4], atol=1.e-14)
        assert_allclose(z.mixing_cm, coupling*b[:, 2])
        assert_array_equal(z.isolated, [True, True, False, False])
        assert_array_equal(np.isinf(z.level_error_bound_cm), ~z.isolated)
        delta = m.truncated(2).levels(b[1])-m.levels(b[1])[:2]
        assert_allclose(np.max(delta), z.level_error_bound_cm[1], atol=1.e-14)
        # Even with V=0 the Ritz states no longer give the lowest pair.
        assert max(m.truncated(2).levels(b[-1])-m.levels(b[-1])[:2]) >= .39
    z = gs.isolation(m, 0, 4, Z)
    assert z.isolated and z.level_error_bound_cm == 0.


def test_interior_band_and_bound():
    rng = np.random.default_rng(850)
    e = np.array([0., 1., 5., 5., 7., 10., 17.])
    a = rng.normal(size=(3, 7, 7))+1j*rng.normal(size=(3, 7, 7))
    v = a+a.swapaxes(-2, -1).conj()
    m = aniso.SpinOrbitModel(e, v*0., v)
    selected = aniso.SpinOrbitModel(e[2:5], v[:, 2:5, 2:5]*0., v[:, 2:5, 2:5])
    b = rng.normal(size=(75, 3))
    z = gs.isolation(m, 2, 3, b)
    assert z.isolated.any() and np.any((z.gap_cm > 0.) & ~z.isolated)
    for i in np.where(z.gap_cm > 0.)[0]:
        error = selected.levels(b[i])+e[2]-m.levels(b[i])[2:5]
        assert abs(error).max() < z.level_error_bound_cm[i]+1.e-12


def test_40_state_intrusion():
    data, _ = bench.replay()
    m = bench.model(data['cobalt'])
    b = np.array([10., 20., 50., 60.])[:, None]*Y
    z = gs.isolation(m, 0, 8, b)
    assert_array_equal(z.isolated, [True, False, False, False])
    assert_allclose(z.gap_cm, [72.801, 55.611, 1.984, -16.492], atol=.001)
    error = m.truncated(8).levels(b[-1])-m.levels(b[-1])[:8]
    assert_allclose(max(abs(error)), 53.742, atol=.001)


def test_native_zeem_and_stevens_conversion():
    records = json.loads(bench.DATA.read_text())
    cases = list(bench.compare(records))
    assert len(cases) == 10
    assert sum(np.size(row['levels']) for row in records['cases'].values()) == 2800
    for name, levels, strength in cases:
        row = records['cases'][name]
        ito, eso = bench.native(row), bench.native(row, 'eso')
        assert_allclose(ito.h0_cm, eso.h0_cm, atol=2.e-11, rtol=0.)
        assert levels['native'] < 3.2e-5 and levels['ito'] < 1.1e-5
        assert levels['projected'] < 1.e-6 and strength['projected'] < 2.e-7
        assert strength['ito'] < 2.2e-6
        assert levels['g'] > .08
        if name.endswith('4'):
            assert_allclose(ito.zeeman, eso.zeeman, atol=1.e-12)
            assert levels['d'] < 1.e-5
        else:
            assert levels['eso'] > .25 and strength['eso'] > .07
            assert levels['d'] > 97.
        if name == 'co10':
            assert_allclose(levels['eso'], 4.5715, atol=.0001)
            assert_allclose(strength['eso'], 1.2379, atol=.0001)


@pytest.mark.parametrize('args', [
    (0, {}, {(1, 1): X}), (1.2, {}, {}), (1, {(1, 0): 1.}, {}),
    (1, {(2, 0): 1.j}, {}), (1, {}, {(2, 0): X}), (1, {}, {(1, -2): Y}),
    (1, {}, {(1, 0): [0., 0., np.nan]}), (1, {}, {(1, 0): 1.}),
    (1, {}, {'1,0': X}), (1, {}, [Z]), (1, {}, {(1, True): X}),
])
def test_bad_inputs(args):
    with pytest.raises(ValueError):
        gs.from_coefficients(*args)


def test_bad_g_and_rank():
    for kwargs in [{}, dict(g=[1, 2]), dict(g=2., zeeman={}), dict(g=2., axes=-np.eye(3)),
                   dict(g=1.j), dict(g=2., normalization='other')]:
        with pytest.raises(ValueError):
            gs.from_coefficients(1.5, {}, **kwargs)
    m = gs.from_coefficients(1.5, {}, g=2.)
    for kwargs in [dict(zfs_rank=1), dict(moment_rank=2), dict(moment_rank=True)]:
        with pytest.raises(ValueError):
            m.truncated(**kwargs)
    for b in [[], 1., [np.nan]*3, X*1j]:
        with pytest.raises(ValueError):
            m.gap_error_bound(m, b)


def test_repair_only_five_printed_moment_factors():
    records = json.loads(bench.DATA.read_text())
    # Each pair is (printed K^2, independent ladder K^2).
    factors = {(5, 3): (3.75, 8.75), (7, 7): (107.25, 53.625),
               (11, 4): (9009., 18018.), (11, 5): (321.75, 160.875),
               (11, 6): (911.625, 1823.25)}
    observed = set()
    for row in records['cases'].values():
        ito = bench.native(row)
        for index, (k, q, *v) in enumerate(row['mu_eso']):
            key = k, abs(q)
            if key in factors:
                native, expected = factors[key]
                assert_allclose(aniso.ito_ratio(k, q)**2, expected)
                fixed = (np.array(v)*np.sqrt(expected/native)).tolist()
                row['mu_eso'][index] = [k, q, *fixed]
                observed.add((k, q))
        assert_allclose(bench.native(row, 'eso').zeeman, ito.zeeman, atol=3.e-12, rtol=0.)
    assert observed == {(k, sign*q) for k, q in factors for sign in (-1, 1)}
