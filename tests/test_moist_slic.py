"""Independent nonlinear residuals, convergence failures and parameter response."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.isodensity_orca import WATER
from electrolites import moist, moist_slic, pressure


def water():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


def medium(**options):
    return moist.Continuum(water(), 'SLIC', 25., slic=moist.SLIC_WATER,
                           lebedev_order=11, **options)


@pytest.mark.parametrize('options', [
    dict(newton_maxiter=0), dict(newton_maxiter=True), dict(newton_maxiter=1.5),
    dict(newton_tol=0.), dict(newton_tol=1.), dict(newton_tol=np.inf),
    dict(newton_tol=np.nan), dict(newton_tol='1.e-10'),
])
def test_invalid(options):
    with pytest.raises(ValueError, match='newton_'):
        medium(**options)


def test_method_and_explicit_mu():
    with pytest.raises(ValueError, match='only to SLIC'):
        moist.Continuum(water(), newton_tol=1.e-10)
    with pytest.raises(ValueError, match='mapping'):
        moist.Continuum(water(), 'SLIC', slic=1.)
    s = medium()
    assert s.newton_tol == 1.e-10 and s.newton_maxiter == 50
    opts = s.settings()
    assert 'mu' not in opts['slic']
    opts['slic']['mu'] = s.slic['mu']
    explicit = moist.Continuum(s.mol, **opts)
    assert explicit.slic == s.slic and explicit.settings() != s.settings()
    assert not s._slic_mu_given and explicit._slic_mu_given


@pytest.mark.parametrize('solver,storage', [('dense', 'dense'), ('iterative', 'dense'),
                                             ('iterative', 'matrix_free')])
def test_density_residual_and_restart(solver, storage):
    s = medium(solver=solver, storage=storage, newton_tol=1.e-12, solver_tol=1.e-13)
    s.build()
    m = s.model
    vn = np.linspace(-.03, .06, len(m.area))
    q = m.charges(None, vn)
    stats = s.solver_info['newton']
    # Independently form the density equation with f=(eps-1)/(eps+1).
    f = 24./26.
    d = moist.operators(np, s._host)[1]
    sigma = q/s._host['area']
    outward = vn+d.T @ q
    field = -(outward+2.*np.pi*sigma)
    h = .5*(np.tanh(-17.1*field+.5)+np.tanh(-.5))
    residual = 2.*np.pi*(1.-2.*f*h)*sigma-f*outward
    ratio = np.linalg.norm(residual)/(f*np.linalg.norm(vn))
    assert ratio < 1.01e-12 and stats['converged']
    assert abs(ratio-stats['relative_residual']) < 2.e-15
    assert stats['iterations'] == stats['last_iterations'] > 0
    np.testing.assert_array_equal(m.charges(None, vn), q)
    assert stats['last_iterations'] == 0
    np.testing.assert_array_equal(m.charges(None, np.zeros_like(vn)), np.zeros_like(q))
    assert stats['relative_residual'] == 0. and stats['solves'] == 3
    s.reset()
    assert s.solver_info is None


def test_budget_and_stalled_search(monkeypatch):
    s = medium(newton_tol=1.e-13, newton_maxiter=1)
    s.build()
    m = s.model
    vn = np.linspace(-.03, .06, len(m.area))
    with pytest.raises(RuntimeError, match='relative residual'):
        m.charges(None, vn)
    info = s.solver_info['newton']
    assert not info['converged'] and info['last_iterations'] == 1
    assert info['relative_residual'] > s.newton_tol
    assert m.q is None
    # A zero step cannot satisfy the Armijo condition away from a root.
    monkeypatch.setattr(m, '_factor', lambda jac: lambda x: np.zeros_like(x))
    with pytest.raises(RuntimeError, match='stalled'):
        m.charges(None, vn)
    assert info['backtracks'] == 21
    with pytest.raises(FloatingPointError, match='not finite'):
        m.charges(None, vn*np.nan)


def test_iterative_residual_correction():
    s = medium(solver='iterative', newton_tol=1.e-2, solver_tol=1.e-13)
    exact = medium(newton_tol=1.e-13)
    dm = scf.RHF(s.mol).run().make_rdm1()
    value = s.kernel(dm)[0]
    ref = exact.kernel(dm)[0]
    raw = .5*s._fields[0] @ s.model.q
    assert abs(raw-ref) > 1.e-10
    assert abs(value-ref) < .05*abs(raw-ref)
    assert abs(value-raw-s.model.residual_energy) < 1.e-15


@pytest.mark.parametrize('cavity,explicit,spin,load', [
    ('DROP', True, 0, True), ('ISODENSITY', False, 0, False),
    ('CFC-DROP', False, 1, False),
])
def test_relaxed_parameters(cavity, explicit, spin, load):
    if spin:
        mol = gto.M(atom='N 0 .01 .1; H 0 .8 -.5; H .12 -.76 -.55',
                    spin=1, basis='sto-3g', verbose=0)
    else:
        mol = water()
    base = dict(eps=18., alpha=.42, beta=-11., gamma=-.35, phi_static=.02)
    direction = dict(eps=4., alpha=.23, beta=-1.1, gamma=.36, phi_static=.1)
    if explicit:
        base['mu'], direction['mu'] = -.13, -.11

    def ref(t):
        params = {k: val+t*direction[k] for k, val in base.items()}
        eps, phi = params.pop('eps'), params.pop('phi_static')
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
        mf = moist.attach(mf, 'SLIC', eps, slic=params, phi_static=phi, cavity=cavity,
                          lebedev_order=11, newton_tol=1.e-13, point_potential=True)
        if load:
            mf = pressure.attach(mf, pv=1., gostshyp=3.)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
        assert mf.converged
        return mf

    wet = ref(0.)
    old = wet.with_solvent.model
    stats = wet.with_solvent.solver_info['newton'].copy()
    values = moist_slic.parameter_derivatives(wet)
    assert values.keys() == base.keys()
    assert wet.with_solvent.model is old
    assert stats == wet.with_solvent.solver_info['newton']
    assert values['phi_static'] == 0.
    exact = sum(values[k]*direction[k] for k in base)
    step = .003
    p, m, pp, mm = [ref(i*step).e_tot for i in (1, -1, 2, -2)]
    assert abs(exact-(8.*(p-m)-pp+mm)/(12.*step)) < 2.e-8


def test_chain_rule_and_matrix_free():
    mol = gto.M(atom='H 0 0 0; He .1 .02 1.3', charge=1, basis='sto-3g', verbose=0)

    def run(slic, **opts):
        mf = moist.attach(scf.RHF(mol), 'SLIC', 20., slic=slic, lebedev_order=11,
                          newton_tol=1.e-12, **opts)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=200)
        assert mf.converged
        return moist_slic.parameter_derivatives(mf)

    a, g = .5, -.5
    s = moist.SLIC_WATER
    d = run(s)
    j = run(dict(s, mu=a*np.tanh(g)))
    k = run(s, solver='iterative', storage='matrix_free', solver_tol=1.e-12)
    assert d['phi_static'] == 1.
    assert abs(j['alpha']+j['mu']*np.tanh(g)-d['alpha']) < 1.e-12
    assert abs(j['gamma']+j['mu']*a/np.cosh(g)**2-d['gamma']) < 1.e-12
    for key in d:
        assert abs(k[key]-d[key]) < 1.e-9


def test_unsupported():
    gas = scf.RHF(water())
    wet = moist.attach(gas, 'SLIC', 20., slic=moist.SLIC_WATER)
    for mf in (gas, wet):
        with pytest.raises(ValueError, match='converged equilibrium'):
            moist_slic.parameter_derivatives(mf)
