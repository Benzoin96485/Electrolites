"""Orbital CCSD MCD against field derivatives, FCI and published real frequencies."""
import numpy as np
import pytest

from benchmarks import ccsd_mcd as bench
from electrolites.cc_polarizability import polarizability
from electrolites.ccsd_mcd import mcd


@pytest.fixture(scope='module')
def tiny():
    mf, _ = bench.hydrogen()
    return bench.model(mf, frozen=0, tight=True)


@pytest.mark.parametrize('spin', [0, 1])
def test_independent_complex_fields(spin):
    r = bench.finite(spin)
    assert r['maximum'] > .02
    assert r['energy'] < 1.e-10 and abs(r['fci']) > 1.e-6
    assert r['alpha'] < 1.e-8 and r['residual'] < 1.e-10
    e, f, ext = r['errors']
    assert f < .26*e and ext < 2.e-9


@pytest.mark.parametrize('kind', ['he', 'triangle'])
def test_exact_spectrum_and_terms(kind):
    for r in bench.poles(kind):
        assert r['relative'] < 2.e-7
        assert r['slope_relative'] < 4.e-7
        assert r['raw_relative'] < 3.e-7
        if kind == 'he':
            assert abs(r['b']) < 1.e-8 and abs(r['a']) > 1.
        else:
            assert abs(r['a']) < 1.e-8 and abs(r['b']) > 1.


def test_bright_pole():
    mf = bench.two_electrons('he')
    d = bench.FullCI(mf, np.zeros(3))
    mc = bench.model(mf, frozen=0, tight=True)
    root = d.terms[np.argmax(abs(d.terms[:, 1])), 0]
    with pytest.raises(RuntimeError, match='pole|response'):
        mcd(mc, root, tol=1.e-10)


def test_empty_beta_sector():
    from benchmarks import cc2_mcd as control
    # This determinant has no beta electrons. Its UCCSD correlation
    # energy vanishes but its magnetic orbital response is nonzero.
    mf = control.hydrogen()
    mc = bench.model(mf, frozen=0, tight=True)
    z = .063+.012j
    origin = np.array([0., .2, .3])
    out = mcd(mc, z, origin=origin, allow_unrestricted=True, derivatives=True)
    chi, slope = control.spectrum(mf, z, origin)
    assert abs(mc.e_corr) < 1.e-12 and abs(out['raw_mcd']) > .01
    assert abs(out['dalpha_dB']-chi).max() < 1.e-9
    assert abs(out['d2alpha_dB_dz']-slope).max() < 1.e-9


@pytest.mark.parametrize('name,origin,values', [
    ('h2', 'mass', (.11846, .53365, .04109)),
    ('hf', 'mass', (.79774, 1.5293, .13365)),
    ('hf', 'H', (.79774, .85829, .08713)),
])
def test_coriani_common_origin(name, origin, values):
    r = bench.verdet(name, 'cc-pvdz', origin=origin)
    got = r['twice_xyz'], r['twice_yzx'], r['verdet_e7']
    np.testing.assert_allclose(got, values, rtol=0., atol=7.e-6 if name == 'h2' else 6.e-5)


def test_frequency_slopes_and_zero(tiny):
    z = .105+.023j
    a = mcd(tiny, [z, -z.conjugate(), .07j, .04, 0., z], derivatives=True, tol=1.e-10)
    assert a['unique_frequencies'] == 4 and a['residual'] < 1.e-10
    assert a['magnetic_residual'] < 1.e-10 and not a['unrestricted']
    t, dt = a['dalpha_dB'], a['d2alpha_dB_dz']
    assert np.array_equal(t, -t.swapaxes(1, 2)) and np.array_equal(dt, -dt.swapaxes(1, 2))
    assert np.array_equal(t[0], t[-1]) and np.array_equal(t[1], t[0].conj())
    assert np.array_equal(dt[1], -dt[0].conj())
    assert not t[2].imag.any() and not t[3].real.any() and not t[4].any()
    assert not a['theta_mcd'][2:5].any() and not dt[4].real.any()
    assert not a['dtheta_domega'][3]
    ref = polarizability(tiny, a['frequency'], tol=1.e-10)
    np.testing.assert_allclose(a['alpha'], ref['alpha'], rtol=0., atol=1.e-9)
    for k, w, step in ((0, z, 1.e-5), (0, z, 1.e-5j), (4, 0., 1.e-5)):
        b = mcd(tiny, [w+step, w-step], tol=1.e-10)
        slope = (b['dalpha_dB'][0]-b['dalpha_dB'][1])/(2*step)
        assert abs(dt[k]-slope).max() < 2.e-8
        if not step.imag:
            slope = (b['theta_mcd'][0]-b['theta_mcd'][1])/(2*step)
            assert abs(a['dtheta_domega'][k]-slope) < 2.e-8


def test_translation_rotation_and_uhf_limit(tiny):
    z = .065+.018j
    mf, r = bench.hydrogen(displaced=True)
    a = mcd(tiny, z, derivatives=True)
    c = mcd(bench.model(tiny._scf.to_uhf(), frozen=0, tight=True), z, derivatives=True,
            allow_unrestricted=True)
    for key in ('dalpha_dB', 'd2alpha_dB_dz'):
        assert abs(c[key]-a[key]).max() < 2.e-7
    assert c['unrestricted']
    mirror = np.diag([-1., 1., 1.])
    mol = mf.mol.set_geom_(mf.mol.atom_coords() @ mirror, unit='Bohr', inplace=False)
    reflected = mol.RHF().run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    for ref, rot in ((mf, r), (reflected, mirror @ r)):
        b = mcd(bench.model(ref, frozen=0, tight=True), z, derivatives=True)
        for key in ('dalpha_dB', 'd2alpha_dB_dz'):
            expect = np.linalg.det(rot)*np.einsum('ia,jb,kc,abc->ijk', rot, rot, rot, a[key])
            assert abs(b[key]-expect).max() < 2.e-7
        assert abs(b['raw_mcd']-a['raw_mcd']) < 2.e-8


@pytest.mark.parametrize('kind', ['uhf', 'rohf'])
def test_open_shell_opt_in(kind):
    mf = bench.reference(kind)
    mc = bench.model(mf, fit=True)
    with pytest.raises(ValueError, match='fixed-M_S'):
        mcd(mc, .07)
    a = mcd(mc, .065+.018j, allow_unrestricted=True, derivatives=True)
    assert a['residual'] < 1.e-8 and a['unrestricted']
    assert abs(a['dalpha_dB']).max() > .01


def test_inputs_and_budget(tiny):
    a = mcd(tiny, 0.)
    assert a['dalpha_dB'].shape == (3, 3, 3) and not a['dalpha_dB'].any()
    assert 'dtheta_domega' not in a
    for point in ([], None, True, .1-.03j, np.nan, [[0.1]]):
        with pytest.raises(ValueError):
            mcd(tiny, point)
    for key, val in [('origin', np.zeros(4)), ('tol', np.nan), ('max_memory', 0.),
                     ('allow_unrestricted', 1), ('derivatives', None), ('max_space', 11)]:
        with pytest.raises(ValueError):
            mcd(tiny, .1j, **{key: val})
    with pytest.raises(ValueError, match='max_memory'):
        mcd(tiny, .1j, max_memory=.01, derivatives=True)
    with pytest.raises(ValueError, match='CCSD'):
        mcd(tiny._scf, .1)


def test_line_rounding_bounds():
    from benchmarks.ccsd_mcd_paper import HARTREE2EV, _envelope
    # Include extrema interior to the interval and both endpoint cases.
    h, gamma = .0005/HARTREE2EV, .0045563
    center = .23
    w = center+gamma*np.array([-.8, -1/np.sqrt(3), 0., 1/np.sqrt(3), .1])
    for a, b in [(0., -2.), (.04, 0.), (.004, 1.8)]:
        lo, hi = _envelope([(center, a, b)], w, gamma)
        values = []
        for energy in center+np.linspace(-h, h, 201):
            bands = bench.broaden(np.array([[energy, a, b]]), w+1j*gamma, include_negative=False)
            values.append(-.5*w*sum(bands)/np.pi)
        np.testing.assert_allclose(lo, np.min(values, axis=0), atol=1.e-9, rtol=1.e-11)
        np.testing.assert_allclose(hi, np.max(values, axis=0), atol=1.e-9, rtol=1.e-11)
