"""Thermal and compositional relaxation of neutral conformer populations."""
import numpy as np
import pytest
from scipy.special import softmax

from electrolites import cosmors as c
from test_cosmors import plain, stored


def profiles():
    m = [[plain([-s, s], a, v, z=(1, 8)) for s, a, v in rows] for rows in (
        [(.010, 25., 20.), (.011, 30., 21.)],
        [(.005, 33., 26.), (.003, 30., 25.), (.004, 31., 25.)],
        [(.012, 12., 13.)])]
    return m, dict(energies=[[0., 1.], [.4, .2, .1], [0.]], degeneracies=[[1, 2], [2, 3, 1], [1]])


def test_singleton_limit():
    ms = [stored('methanol'), stored('solvent water')]
    x = [0., 1.]
    a = c.conformer_response([[m] for m in ms], x)
    b = c.activity_response(ms, x)
    for k, v in b.items():
        if not k.startswith('contact'):
            np.testing.assert_allclose(a[k], v, atol=1e-10, rtol=0.)
    np.testing.assert_array_equal(a['populations'], [[1.], [1.]])


def test_degenerate_duplicates_and_conductor_units():
    m = plain([0.], 23.)
    d = plain([0.], 23.)
    s = plain([0.], 21.)
    m.e_diel, d.e_diel = -.5, -1.  # deliberately misleading
    m.e_conductor, d.e_conductor = -10., -10.+.7/c.KJ
    a = c.conformer_response([[m, d], [s]], [.2, .8], degeneracies=[[1, 2], [1]])
    q = 2.*np.exp(-.7/(c.R*c.T0))
    p = np.array([1., q])/(1.+q)
    np.testing.assert_allclose(a['populations'][0], p, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(a['pure_populations'][0], p, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(a['dpopulations_dT'][0], [-1.*p.prod()*.7/(c.R*c.T0**2),
                                                        p.prod()*.7/(c.R*c.T0**2)], atol=1e-13)
    equivalent = c.conformer_response([[m, d, d], [s]], [.2, .8], energies=[[15., 15.7, 15.7], [9.]])
    assert a['populations'][0][1] == pytest.approx(equivalent['populations'][0][1:].sum(), abs=1e-12)
    for key in ('ln_gamma', 'partial_h', 'dln_gamma_dn'):
        np.testing.assert_allclose(a[key], equivalent[key], atol=1e-12)


@pytest.mark.parametrize('comp', [[.2, .5, .3], [0., .4, .6], [0., 0., 1.]])
def test_relaxation(comp):
    m, opt = profiles()
    x = np.array(comp)
    t = 310.
    a = c.conformer_response(m, x, t, **opt)
    p = a['populations']
    assert a['residual'] < 2e-11 and a['min_curvature'] > .01
    y = np.concatenate([pi*xi for pi, xi in zip(p, x)])
    v = c.ln_gamma(sum(m, []), y, t, reference='conductor')
    split = np.split(v, [2, 5])
    for i, pi in enumerate(p):
        e = np.array(opt['energies'][i])
        w = np.array(opt['degeneracies'][i])
        expected = softmax(np.log(w)-e/(c.R*t)-split[i])
        np.testing.assert_allclose(pi, expected, atol=2e-11, rtol=0.)
    j = a['dln_gamma_dn']
    np.testing.assert_allclose(x @ j, 0., atol=1e-11)
    np.testing.assert_allclose(j @ x, 0., atol=1e-11)
    np.testing.assert_allclose(j, j.T, atol=1e-11, rtol=0.)
    # Contribution from relative energies represents redistribution only.
    delta = [(r-s) @ e for r, s, e in zip(p, a['pure_populations'], opt['energies'])]
    assert x @ a['partial_h_conformer'] == pytest.approx(x @ delta, abs=2e-11)
    dt = .02
    plus, minus = (c.conformer_response(m, x, temp, **opt) for temp in (t+dt, t-dt))
    for key in ('populations', 'pure_populations', 'ln_gamma'):
        diff = (np.hstack(plus[key])-np.hstack(minus[key]))/(2.*dt)
        np.testing.assert_allclose(np.hstack(a['d'+key+'_dT']), diff, atol=5e-9, rtol=0.)
    for i, e in enumerate(np.eye(3)):
        def change(h):
            return c.conformer_response(m, (x+h*e)/(1.+h), t, **opt)
        for h in (2e-5, 1.e-5):
            if x[i] > 0.:
                stencil = [change(h), change(-h)]
                coeff = np.array([1., -1.])/(2.*h)
            else:
                # Strongly curved dilute branch with |dln_gamma/dn| > 100.
                stencil = [a]+[change(k*h) for k in range(1, 5)]
                coeff = np.array([-25., 48., -36., 16., -3.])/(12.*h)
            for key in ('ln_gamma', 'populations'):
                diff = coeff @ np.array([np.hstack(s[key]) for s in stencil])
                d = a['d'+key+'_dn']
                np.testing.assert_allclose(d[:, i] if key == 'ln_gamma' else np.vstack(d)[:, i],
                                           diff, atol=2e-7, rtol=0.)


def test_reject_unstable_stationary_point():
    ms = [plain([-s, s], 20., 25., z=(1, 8)) for s in (.012, 0.)]
    y = [.5, .5]
    # Choose offsets making this stationary despite negative free-energy curvature.
    a = c.activity_response(ms, y, reference='conductor')
    assert 1.+a['dln_gamma_dn'][0, 0] < -.39
    e = -c.R*c.T0*a['ln_gamma']
    with pytest.raises(RuntimeError, match='unstable'):
        c.conformer_response([ms], [1.], energies=[e])


def test_input_and_convergence_guards():
    m, opt = profiles()
    with pytest.raises(ValueError, match='e_conductor'):
        c.conformer_response(m, [.2, .4, .4])
    with pytest.raises(ValueError, match='neutral'):
        c.conformer_response([[plain([.01], 20.)]], [1.])
    with pytest.raises(ValueError, match='composition'):
        c.conformer_response([[plain([0.], 20., z=[1]), plain([0.], 20.)]], [1.])
    with pytest.raises(ValueError, match='nonempty'):
        c.conformer_response([[]], [1.])
    with pytest.raises(ValueError, match='positive'):
        c.conformer_response(m[:1], [1.], energies=[[0., 1.]], degeneracies=[[1., 0.]])
    with pytest.raises(RuntimeError, match='did not converge'):
        c.conformer_response(m, [.2, .4, .4], max_cycle=1, **opt)
