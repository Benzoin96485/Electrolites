"""NLE electrostatic response, optical controls and local-limit constraints."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.isodensity_orca import WATER
from electrolites import drop, moist, moist_nle, pressure


def molecule():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


def medium(**opts):
    return moist.Continuum(molecule(), 'NLE', 20., **opts)


@pytest.mark.parametrize('overrides', [
    dict(eps_inf=None), dict(correlation_length=None), dict(correlation_length=0.),
    dict(correlation_length=np.inf), dict(correlation_length=-1.), dict(eps_inf=.99),
    dict(eps_inf=np.nan), dict(eps_inf=21.), dict(eps_inf='1.8'), dict(eps_inf=True),
    dict(refractive_index=.99), dict(refractive_index=False), dict(refractive_index=np.inf),
    dict(eps_inf=None, refractive_index=5.),
])
def test_invalid_input(overrides):
    opts = dict(eps_inf=2., correlation_length=25.)
    with pytest.raises(ValueError):
        medium(**{**opts, **overrides})


def test_optical_settings():
    with pytest.raises(ValueError, match='only to NLE'):
        moist.Continuum(molecule(), 'SSVPE', 10., refractive_index=1.4)
    index = medium(refractive_index=1.4, correlation_length=25.)
    explicit = medium(refractive_index=1.6, eps_inf=1.4**2, correlation_length=25.)
    assert index.eps_inf == explicit.eps_inf
    assert index.settings()['eps_inf'] is None
    assert explicit.settings()['refractive_index'] is None
    for s in (index, explicit):
        assert moist.Continuum(s.mol, **s.settings()).settings() == s.settings()
    opts = {**index.settings(), 'refractive_index': 1.5}
    assert moist.Continuum(index.mol, **opts).eps_inf == 2.25


@pytest.mark.parametrize('source', ['potential', 'mixed'])
def test_spherical_monopole(source):
    r, eps, high, length = 3.5, 6., 1.8, 12.
    x = np.sqrt(eps/high)*r/length
    c, d = 1./eps, 1./high
    z = 1./(1.+x)
    w = (d-c)*x*z*z
    # Analytic derivatives of the continuous central-charge expression.
    exact = dict(eps=(-(1.-z)*c-.5*w)/(2.*r*eps),
                 eps_inf=(-d*z+.5*w)/(2.*r*high),
                 correlation_length=w/(2.*r*length))
    mol = gto.M(atom='He', verbose=0)
    errors = []
    for points in (110, 590):
        s = moist.Continuum(mol, 'NLE', eps, eps_inf=high, correlation_length=length,
                            nle_source=source)
        s.surface = drop.build([[0., 0., 0.]], [r], points)
        s.model = s._make_model(np, s.surface)
        v = np.full(points, 1./r)
        d = moist_nle._derivatives(s, v, -v/r)
        errors.append(max(abs(d[key]/val-1.) for key, val in exact.items()))
    assert errors[1] < .005 and errors[1] < errors[0]


@pytest.mark.parametrize('source,mode', [
    ('potential', 'static'), ('mixed', 'static'), ('potential', 'contour'),
    ('mixed', 'contour'), ('mixed', 'pressure'), ('mixed', 'uhf'),
])
def test_relaxed_parameters(source, mode):
    if mode == 'uhf':
        mol = gto.M(atom='N 0 .01 .1; H 0 .8 -.5; H .12 -.76 -.55',
                    spin=1, basis='sto-3g', verbose=0)
    else:
        mol = molecule()
    base = dict(eps=15., correlation_length=27.)
    direction = dict(eps=4., correlation_length=-8.)
    if mode in ('pressure', 'contour'):
        base['refractive_index'], direction['refractive_index'] = 1.45, .3
    else:
        base['eps_inf'], direction['eps_inf'] = 2., -.4

    def ref(t):
        params = {k: val+t*direction[k] for k, val in base.items()}
        mf = scf.UHF(mol) if mode == 'uhf' else scf.RHF(mol)
        cavity = 'ISODENSITY' if mode == 'contour' else 'DROP'
        mf = moist.attach(mf, 'NLE', **params, cavity=cavity, nle_source=source,
                          lebedev_order=11, point_potential=(mode != 'pressure'))
        if mode == 'pressure':
            mf = pressure.attach(mf, pv=1., gostshyp=2.)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=200)
        assert mf.converged
        return mf

    wet = ref(0.)
    model = wet.with_solvent.model
    stats = wet.with_solvent.solver_info.copy()
    d = moist_nle.parameter_derivatives(wet)
    assert model is wet.with_solvent.model and stats == wet.with_solvent.solver_info
    assert d.keys() == base.keys() | {'eps_inf'}
    expected = sum(d[k]*direction[k] for k in base)
    step = .004
    p, m, pp, mm = [ref(i*step).e_tot for i in (1, -1, 2, -2)]
    assert abs((8.*(p-m)-pp+mm)/(12.*step)-expected) < 2.e-8


def ionic_case(source, **options):
    mol = gto.M(atom='He .1 .02 1.3; H 0 0 0', charge=1, basis='sto-3g', verbose=0)
    return moist.attach(scf.RHF(mol), 'NLE', 12., correlation_length=25.,
                        nle_source=source, lebedev_order=11, **options)


@pytest.mark.parametrize('source', ['potential', 'mixed'])
def test_matrix_free_response(source):
    dense = ionic_case(source, eps_inf=1.4**2).run(conv_tol=1.e-13)
    free = ionic_case(source, refractive_index=1.4, solver='iterative', storage='matrix_free',
                      solver_tol=1.e-12, solver_block_size=29).run(conv_tol=1.e-13)
    a, b = map(moist_nle.parameter_derivatives, (dense, free))
    assert abs(dense.e_tot-free.e_tot) < 1.e-10
    assert a.keys() == {'eps', 'eps_inf', 'correlation_length'}
    for key in a:
        assert abs(a[key]-b[key]) < 2.e-10
    assert abs(2.8*b['eps_inf']-b['refractive_index']) < 1.e-14


@pytest.mark.parametrize('source', ['potential', 'mixed'])
def test_local_limit(source):
    # The local constraint varies both permittivities at the same rate.
    wet = ionic_case(source, eps_inf=12.).run(conv_tol=1.e-13)
    d = moist_nle.parameter_derivatives(wet)
    assert abs(d['correlation_length']) < 1.e-14

    def energy(t):
        eps = 12.+t
        m = moist.attach(scf.RHF(wet.mol), 'NLE', eps, eps_inf=eps, lebedev_order=11,
                         nle_source=source, correlation_length=25.)
        return m.run(conv_tol=1.e-13).e_tot

    h = .001
    assert abs((energy(h)-energy(-h))/(2.*h)-d['eps']-d['eps_inf']) < 1.e-9


def test_nonstationary():
    mf = ionic_case('mixed', eps_inf=1.8)
    for obj in (mf, mf.undo_solvent()):
        with pytest.raises(ValueError, match='converged equilibrium'):
            moist_nle.parameter_derivatives(obj)
