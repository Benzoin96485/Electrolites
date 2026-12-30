"""Temperature and amount derivatives of openCOSMO-RS activities."""
import numpy as np
import pytest

from electrolites import cosmors as c
from test_cosmors import plain, stored


def real_mixture(parameters='24a'):
    return [stored(k, parameters=parameters) for k in ('acetone', 'methanol', 'solvent water')]


def test_independent_contact_energies():
    """opencosmorspy 1.0.0 pm_E/aim_E at dilute acetone in pure water, kJ/mol."""
    # The opencosmorspy 1.0.0 reader uses this conversion for ORCA surfaces.
    ms = [stored(k, bohr=.52917721092) for k in ('acetone', 'solvent water')]
    a = c.activity_response(ms, [0, 1])
    assert a['partial_h_misfit'] == pytest.approx([-2.03818425121, 0.], abs=2e-10)
    assert a['partial_h_hb'] == pytest.approx([-6.86371159844, 0.], abs=2e-10)
    assert a['contact_h_misfit'] == pytest.approx([-3.03014874354, 0.], abs=2e-10)
    assert a['contact_h_hb'] == pytest.approx([-12.08910039792, 0.], abs=2e-10)
    assert a['g_excess'] == pytest.approx(0., abs=1e-11)
    assert a['h_excess'] == pytest.approx(0., abs=1e-11)


@pytest.mark.parametrize('composition', [[.21, .28, .51], [0., .3, .7], [0., 0., 1.]])
@pytest.mark.parametrize('pars,ref,comb,t', [('24a', 'pure', True, c.T0),
                                            ('orca7', 'conductor', False, 330.)])
def test_ternary_response(composition, pars, ref, comb, t):
    x = np.array(composition)
    ms = real_mixture(pars)
    opts = dict(reference=ref, combinatorial=comb)
    a = c.activity_response(ms, x, t, **opts)
    j = a['dln_gamma_dn']
    value = c.ln_gamma(ms, x, t, **opts)
    np.testing.assert_allclose(a['ln_gamma'], value, atol=2e-11, rtol=0.)
    np.testing.assert_allclose(x @ j, 0., atol=2e-11)
    np.testing.assert_allclose(j @ x, 0., atol=2e-11)
    np.testing.assert_allclose(j, j.T, atol=2e-11, rtol=0.)
    for part in ('_misfit', '_hb', ''):
        np.testing.assert_allclose(x @ a['partial_h'+part], x @ a['contact_h'+part],
                                   atol=2e-10, rtol=0.)
    for dt in (.08, .04):
        diff = (c.ln_gamma(ms, x, t+dt, **opts)-c.ln_gamma(ms, x, t-dt, **opts))/(2.*dt)
        np.testing.assert_allclose(a['dln_gamma_dT'], diff, atol=7e-9, rtol=0.)
    for k, e in enumerate(np.eye(len(x))):
        def change(h):
            return c.ln_gamma(ms, (x+h*e)/(1.+h), t, **opts)
        for dn in (2e-5, 1e-5):
            if x[k] == 0.:
                diff = (-3.*value+4.*change(dn)-change(2.*dn))/(2.*dn)
            else:
                diff = (change(dn)-change(-dn))/(2.*dn)
            np.testing.assert_allclose(diff, j[:, k], atol=3e-7, rtol=0.)
    if ref == 'pure':
        assert a['h_excess'] == pytest.approx(x @ a['partial_h'], abs=1e-12)
        assert a['s_excess'] == pytest.approx((a['h_excess']-c.R*t*(x @ value))/t, abs=1e-12)
    else:
        assert 'h_excess' not in a


def test_closed_form_hydrogen_bonds():
    """Symmetric two-type mixture with no misfit. Only cross contacts interact."""
    area = c.PARAMETERS['a_eff']
    s = .0131
    ms = [plain([-s], area, z=(1,), alpha=0.), plain([s], area, alpha=0.)]
    for t in (277., 350., 920.):
        a = c.activity_response(ms, [.5, .5], t, step=None)
        p = ms[0].parameters
        hb = -area*p['c_hb']*(s-p['sigma_hb'])**2
        f = 1.-p['c_hb_t']+p['c_hb_t']*c.T0/t
        q = np.exp(-hb*max(0., f)/(c.R*t))
        h = hb*(f+p['c_hb_t']*c.T0/t) if f > 0. else 0.
        np.testing.assert_allclose(a['ln_gamma'], -.5*np.log((1.+q)/2.), atol=1e-12)
        np.testing.assert_allclose(a['partial_h'], .5*h*q/(1.+q), atol=1e-12)
        np.testing.assert_allclose(a['dln_gamma_dn'], (q-1.)/2.*np.array([[1., -1.], [-1., 1.]]),
                                   atol=1e-12)
    t = 3.*c.T0
    np.testing.assert_allclose(c.ln_gamma(ms, [.5, .5], t), 0., atol=1e-12)
    with pytest.raises(ValueError, match='hydrogen-bond cutoff'):
        c.activity_response(ms, [0., 1.], t)
    # The temperature kink does not affect non-H-bonding surfaces.
    a = c.activity_response(ms[1:], [1.], t)
    assert a['partial_h'][0] == 0.


def test_only_combinatorial():
    ms = [plain([0.], a, volume=v) for a, v in [(23., 12.), (45., 20.), (52., 21.)]]
    x = np.array([0., .9, .1])
    a = c.activity_response(ms, x)
    np.testing.assert_array_equal(a['partial_h'], np.zeros(3))
    e = np.array([1., -2., 1.])
    h = 1e-5
    diff = (-3.*c.ln_gamma(ms, x)+4.*c.ln_gamma(ms, x+h*e)-c.ln_gamma(ms, x+2.*h*e))/(2.*h)
    np.testing.assert_allclose(a['dln_gamma_dn'] @ e, diff, atol=1e-9)
    no_comb = c.activity_response(ms, x, combinatorial=False)
    np.testing.assert_allclose(no_comb['dln_gamma_dn'], 0., atol=1e-14)


def test_response_validation():
    ms = real_mixture()
    with pytest.raises(MemoryError, match='coarser'):
        c.activity_response(ms, [.2, .7, .1], max_memory=.0001)
    with pytest.raises(ValueError, match='mole fractions'):
        c.activity_response(ms, [0., 0., 0.])
    with pytest.raises(ValueError, match='temperature'):
        c.activity_response(ms, [.2, .7, .1], 0.)
    with pytest.raises(ValueError, match='same parameters'):
        c.activity_response([ms[0], stored('methanol', parameters='orca7')], [.5, .5])
    # Large but finite *log* activities should not overflow the kernel.
    hot = plain([.5], 30.)
    a = c.activity_response([hot], [1.], reference='conductor')
    assert a['ln_gamma'][0] > 1e3
    np.testing.assert_allclose(a['dln_gamma_dn'], 0., atol=1.e-10)
