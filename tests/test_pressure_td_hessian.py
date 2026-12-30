"""Moving pressure cavity, signed TD response and independent energy derivatives."""
from copy import copy

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import libxc

from benchmarks.pressure_td import match, solve
from benchmarks.pressure_td_hessian import benchmark
from benchmarks.triplet_grad import _polish
from benchmarks.utd_cpcm import _perturb
from electrolites import (pressure, pressure_td, pressure_td_hessian as hess, tda_hessian,
                          utd_hessian)
from electrolites._pressure_td_surface import Stationary, _polynomial
from electrolites._td_pressure import Field


def close(left, right, tol=2.e-9):
    np.testing.assert_allclose(left, right, atol=tol, rtol=0.)


def _fourth(fn, step):
    return (8.*(fn(step)-fn(-step))-(fn(2.*step)-fn(-2.*step)))/(12.*step)


@pytest.mark.parametrize('suppress', [False, True])
def test_switched_fourth_derivative_and_six_moment_curvature(suppress):
    lo, hi = pressure.TRACE_WINDOW
    f = np.array([-.81, -.37, .24, .52, .79, 2., -1.9])
    target = pressure._reciprocal(f*hi, suppress, fourth=True)[4]*hi**5
    numeric = _fourth(lambda x: pressure._reciprocal((f+x)*hi, suppress, third=True)[3]*hi**4, 2.e-5)
    np.testing.assert_allclose(target, numeric, atol=2.e-5, rtol=2.e-8)
    close(pressure._reciprocal(np.array([-lo, 0., lo/2]), suppress, fourth=True), 0., 0.)
    rows = np.random.default_rng(631).normal(size=(len(f), 6))
    rows[:, 1] = f
    _, grad, h = _polynomial(rows*hi, suppress)
    for i, d in enumerate(np.eye(6)):
        def evaluate(x):
            val, first, _ = _polynomial((rows+x*d)*hi, suppress)
            return np.column_stack((val, hi*first))
        numeric = _fourth(evaluate, 1.e-5)
        ref = np.column_stack((grad[:, i]*hi, h[:, i]*hi**2))
        np.testing.assert_allclose(numeric, ref, atol=3.e-6, rtol=2.e-8)


@pytest.mark.parametrize('surface', ['SWIG', 'ISWIG', 'DROP'])
def test_explicit_surface_through_second_order(surface):
    result = solve('water_rhf_pv', surface=surface)
    field = result._field
    model, d = field.model, field.dm
    z, q = np.random.default_rng(453).normal(size=(2, *d.shape))*.015
    z, q = z+z.T, q+q.T
    ch = np.stack((d, z, q))
    s = Stationary(result, ch[None], np.empty((0, *d.shape)), True, 1000.)
    close(s.gradient, field.explicit(z, q)['gradient'], 1.e-10)
    dr = np.array([[.1, -.7, -.3], [-.5, .05, .3], [.2, .3, -.6]])

    def evaluate(x):
        mol = result.mol.set_geom_(result.mol.atom_coords()+x*dr, unit='bohr', inplace=False)
        other = copy(model).reset(mol).build()
        f = Field(other, d)
        v = other.kernel(d)[1]
        operators = np.stack((v+f.response(z)+f.third(q), v, 2.*f.response(q)))
        return np.r_[f.explicit(z, q)['gradient'].ravel(), operators.ravel()]

    expected = np.r_[s.h[:9, :9] @ dr.ravel(), np.einsum('kxij,x->kij', s.v1[:, :9], dr.ravel()).ravel()]
    close(_fourth(evaluate, .0001), expected, 2.e-8)
    # Setting the two excited densities to zero recovers the separate
    # static implementation, including the explicit ground-state Fock derivative.
    ch[1:] = 0.
    gs = Stationary(result, ch[None], np.empty((0, *d.shape)), True, 1000.)
    h, v = model.fixed_derivatives(d)
    close(gs.h[:9, :9], h.transpose(0, 2, 1, 3).reshape(9, 9), 1.e-10)
    close(gs.v1[1, :9], v.reshape(9, *d.shape), 1.e-10)


CASES = [
    ('water_rhf_pv', {}), ('water_rhf_pv', dict(full=True, surface='DROP')),
    ('water_cpcm', dict(full=True)), ('water_cpcm', dict(triplet=True, solvent='eq')),
    ('water_pv_only', dict(full=True, triplet=True, solvent='opt', surface='SWIG')),
    ('nh2_uhf', dict(solvent='eq', surface='SWIG')), ('nh2_uhf', dict(full=True, surface='DROP')),
    ('water_pbe', dict(solvent='opt', full=True)), ('water_pbe', dict(triplet=True, xc='tpssh')),
    ('nh2_pbe0', dict(xc='tpss', full=True)), ('nh2_pbe0', dict(solvent='opt', xc='cam-b3lyp')),
]


def _xc(name, opts):
    if 'pbe' in name and not libxc.test_deriv_order(opts.get('xc', 'pbe'), 4):
        pytest.skip('requires fourth XC derivatives')


@pytest.mark.parametrize('name,opts', CASES)
def test_moving_and_static_susceptibilities(name, opts):
    _xc(name, opts)
    td = solve(name, level=0, **opts)
    a = pressure_td.analyze(td)
    out = hess.analyze(td)
    b = hess.analyze(td, nuclear=False)
    for item in (out, b):
        for key in ('energy', 'excitation', 'dipole'):
            close(item[key], a[key])
        assert item['backend'] == 'cpu'
        for key in ('asymmetry', 'ground_asymmetry', 'root_residual', 'cpscf_residual',
                    'cptda_residual' if td.tda and td.singlet is not None else 'cptd_residual'):
            assert item[key] < 1.e-8
    close(out['gradient'], a['gradient'])
    close(out['pressure']['gradient'], a['pressure']['gradient'])
    close(out['hessian'].sum(axis=0), 0., 1.e-8)
    close(out['dipole_derivative'].sum(axis=0), 0., 1.e-8)
    close(out['ground_dipole_derivative'].sum(axis=0), 0., 1.e-8)
    for key in ('dipole_dipole', 'ground_dipole', 'ground_dipole_dipole'):
        close(out[key], b[key])
    p = out['parameters']
    for key in ('hessian', 'field', 'ground_hessian', 'ground_field'):
        close(p[key], b['parameters'][key])
    for key in ('hessian', 'field'):
        close(p['excitation_'+key][1], 0.)
    close(p['excitation_geometry'][1], 0.)
    close(p['geometry'][1], pressure.GPA*td._field.model.surface.volume_gradient())
    if td.singlet is False and 'optical' in p['names']:
        for key in ('geometry', 'gradient', 'field', 'hessian'):
            close(p[key][-1], 0.)
    if 'optical' in p['names']:
        close(p['ground_hessian'][-1], 0.)


@pytest.mark.parametrize('name,opts', [
    ('water_vacuum', {}), ('water_cpcm_only', dict(full=True, triplet=True)),
    ('nh2_uhf', dict(dg=-50., solvent='opt')), ('nh2_uhf', dict(dg=-50., full=True)),
])
def test_zero_pressure_limit(name, opts):
    td = solve(name, **opts)
    reference = copy(td._original)
    reference.e, reference.xy = td._bare.e, td._bare.xy
    reference.nstates, reference.converged = td._bare.nstates, td._bare.converged
    if td.singlet is None:
        x = utd_hessian.analyze(reference)
    else:
        x = tda_hessian._second(reference, 1, 1.e-6, 512, 1.e-7, None, full=not td.tda)
    p = hess.analyze(td)
    for key in ('energy', 'gradient', 'hessian'):
        close(x[key], p[key], 2.e-8)
    close(p['pressure']['gradient'], 0.)
    assert abs(p['parameters']['gradient'][0]) > 1.e-5


def test_pv_only_is_geometric():
    vac, pv = [solve(k, full=True) for k in ('water_vacuum', 'water_pv_only')]
    a, b = hess.analyze(vac), hess.analyze(pv)
    for key in ('dipole', 'excitation', 'dipole_derivative', 'dipole_dipole'):
        close(a[key], b[key])
    p = pv._field.model
    close(b['hessian']-a['hessian'], p.pv*pressure.GPA*p.volume_hessian())
    close(b['gradient']-a['gradient'], p.pv*b['parameters']['geometry'][1])


@pytest.mark.parametrize('name,opts', [
    ('water_rhf_pv', dict(full=True)), ('water_rhf_pv', dict(surface='SWIG', triplet=True)),
    ('water_cpcm', dict(full=True, solvent='eq')), ('water_vacuum', {}),
    ('nh2_uhf', dict(solvent='opt', full=True, state=2)), ('nh2_uhf', dict(surface='DROP')),
])
def test_displaced_gradients_and_dipoles(name, opts):
    b = benchmark(name, fd='direction', **opts)
    assert b['minimum_overlap'] > .9999
    for key, errors in b['errors'].items():
        assert errors[-1] < 1.e-7, (key, errors)


@pytest.mark.parametrize('name,opts', [('water_rhf_pv', {}), ('nh2_uhf', dict(full=True))])
def test_direct_energy_second_differences(name, opts):
    b = benchmark(name, energy=True, **opts)
    for key, errors in b['energies'].items():
        assert np.max(np.abs(errors[-1])) < 2.e-6, (key, errors)


@pytest.mark.parametrize('liquid,eq', [('MCH', False), ('ACN', True)])
def test_curved_material_path(liquid, eq):
    def solution(p):
        row = pressure_td.tait(liquid, p)
        result = solve('water_rhf_pv', solvent='eq' if eq else 'opt', full=True,
                       dg=p-50., dv=p-5., ds=row['eps']-8., do=row['optical']-1.9)
        return row, result

    p = .25
    row, td = solution(p)
    a = hess.analyze(td)
    rates = dict(static=row['static_slope'], static_curvature=row['static_curvature'])
    if not eq:
        rates.update(optical=row['optical_slope'], optical_curvature=row['optical_curvature'])
    expected = hess.path(a, **rates)
    parts = ('ground', 'excitation', 'total')

    def displaced(x):
        r, other = solution(p+x)
        root = match(td, 1, other)[0]+1
        d = pressure_td.analyze(other, root)
        slope = pressure_td.slopes(d, static=r['static_slope'], optical=0. if eq else r['optical_slope'])
        return np.r_[r['static_slope'], r['optical_slope'], [slope[key] for key in parts],
                     -d['dipole'], d['gradient'].ravel()]

    numeric = _fourth(displaced, .0005)
    close(numeric[:2], [row['static_curvature'], row['optical_curvature']], 1.e-7)
    close(numeric[2:5], [expected[k]['curvature'] for k in parts])
    close(numeric[5:8], expected['total']['field'], 1.e-8)
    close(numeric[8:], expected['total']['geometry'].ravel(), 1.e-8)


def test_nonlinear_pressure_path():
    td = solve('water_rhf_pv', full=True)
    a = hess.analyze(td, nuclear=False)
    p = hess.path(a, gostshyp=.7, pv=.4, gostshyp_curvature=1.1, pv_curvature=-.5)

    def first(t):
        other = solve('water_rhf_pv', full=True, dg=.7*t+.55*t*t, dv=.4*t-.25*t*t)
        b = pressure_td.analyze(other, match(td, 1, other)[0]+1, gradient=False)
        return pressure_td.slopes(b, gostshyp=.7+1.1*t, pv=.4-.5*t)['total']

    close(_fourth(first, .005), p['total']['curvature'], 1.e-10)


def _heh(bias=None):
    mol = gto.M(atom='He 0 0 -.3; H 0 0 .61', basis='sto-3g', charge=1, verbose=0)
    mf = scf.RHF(mol)
    if bias is not None:
        _perturb(mf, bias)
    mf = pressure.attach(mf, 4., 3., lebedev_order=11)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    _polish(mf)
    return pressure_td.solve(mf, tda=False)


def test_one_pair_charged_origin_and_abstract_fields():
    td = _heh()
    shift = np.array([.3, -.2, .7])
    a = hess.analyze(td)
    b = hess.analyze(td, origin=shift)
    close(a['separation'], 2.*a['excitation'])
    close(a['dipole_derivative'].sum(axis=0), np.eye(3))
    close(b['dipole'], a['dipole']-shift)
    for key in ('dipole_dipole', 'dipole_derivative', 'hessian'):
        close(a[key], b[key])
    close(a['dipole_dipole'], hess.polarizability(td))
    multi = hess.multipoles(td)
    close(a['dipole_dipole'], multi['dipole_dipole'])
    close(a['dipole'], multi['dipole'])
    s = td.mol.intor_symmetric('int1e_ovlp')
    x = np.array([[.2, -.37], [-.37, .15]])
    p = hess.operators(td, [x, s])
    close(p['gradient'][1], 2.)
    close(p['hessian'][1], 0.)
    close(p['parameters']['field'][:, 1], 0.)

    def first(t):
        data = pressure_td.analyze(_heh(x*t), gradient=False)
        return np.sum(data['density']*x)

    close(_fourth(first, 1.e-4), p['hessian'][0, 0])
    assert abs(p['hessian'][0, 0]) > 1.e-6


def test_rejections_and_separation():
    td = solve('water_cpcm', nstates=1)
    for state in (0, 2, True):
        with pytest.raises(ValueError, match='one-based'):
            hess.analyze(td, state)
    with pytest.raises(ValueError, match='isolated'):
        hess.analyze(td, min_gap=.3)
    with pytest.raises(MemoryError):
        hess.analyze(td, max_memory=.01)
    for opt in (dict(min_gap=0.), dict(root_tol=True), dict(max_memory=np.inf), dict(nuclear=0)):
        with pytest.raises(ValueError):
            hess.analyze(td, **opt)
    for bad in ([np.zeros((3, 3))], [np.triu(np.ones((7, 7)))], [np.full((7, 7), np.inf)]):
        with pytest.raises(ValueError):
            hess.operators(td, bad)
    with pytest.raises(TypeError):
        hess.analyze(td._bare)
    td._original.with_solvent.eps = 5.
    with pytest.raises(ValueError, match='stale'):
        hess.analyze(td)
    dry = solve('water_rhf')
    a = hess.analyze(dry, nuclear=False)
    for rates in (dict(vacuum=1.), dict(static=.1), dict(optical_curvature=.1), dict(gostshyp=np.nan)):
        with pytest.raises((TypeError, ValueError)):
            hess.path(a, **rates)
    biased = solve('water_rhf', field=np.array([.001, -.002, .003]))
    with pytest.raises(NotImplementedError, match='core Hamiltonian'):
        hess.analyze(biased)
    assert np.isfinite(hess.polarizability(biased)).all()
    stale = solve('nh2_uhf')
    stale._bare._scf.mo_coeff[1, 0, 0] += .01
    with pytest.raises(ValueError, match='stale pressure density'):
        hess.analyze(stale)
    dry._field.model.gostshyp = 2.
    with pytest.raises(ValueError, match='stale'):
        hess.kernel(dry)


def test_unrestricted_collinear_spin_fields():
    mol = gto.M(atom='N 0 0 .10; H .1 .8 -.52; H 0 -.82 -.5', spin=1, basis='sto-3g', verbose=0)
    r = mol.intor_symmetric('int1e_r', comp=3)
    ops = np.stack((r, r*np.array([1., -1., .3])[:, None, None]))

    def build(t=0., dp=0.):
        mf = scf.UHF(mol)
        if t:
            _perturb(mf, t*ops[:, 1])
        mf = pressure.attach(mf, 4.+dp, 3., lebedev_order=11)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
        _polish(mf, tol=2.e-12)
        return pressure_td.solve(mf, nstates=3, tda=False)

    td = build()
    a = hess.operators(td, ops)
    regular = hess.operators(td, r)
    close(a['hessian'][0, 0], regular['hessian'][0, 0])
    close(a['gradient'][0], regular['gradient'][0])
    assert abs(a['hessian'][1, 1]-regular['hessian'][1, 1]) > 1.e-4

    def values(other):
        k = match(td, 1, other)[0]+1
        d = pressure_td.analyze(other, k, gradient=False)
        return np.einsum('skij,sij->k', ops, d['density'])

    close(_fourth(lambda t: values(build(t=t)), 1.e-4), a['hessian'][1], 1.e-7)
    close(_fourth(lambda t: values(build(dp=t)), .001), a['parameters']['field'][0], 2.e-8)
    with pytest.raises(ValueError, match='separate spin'):
        hess.operators(_heh(), ops)



@pytest.mark.parametrize('surface', ['SWIG', 'ISWIG', 'DROP'])
def test_finite_grid_rotation(surface):
    d = benchmark('water_rhf_pv', order=11, full=True, surface=surface, rotation=True)
    rot = d['rotation']
    # The finite sphere grid is fixed in the lab frame. Forcing rotational
    # invariance of this Hessian would contradict the pressure energies.
    assert abs(rot['curvature']) > 1.e-3
    assert abs(rot['richardson'][0]) < 5.e-8
    assert abs(rot['richardson'][1]) < 2.e-6


def test_combined_geometry_field_and_pressure():
    large = benchmark('water_cpcm', full=True, combined=True, combined_step=.004)
    small = benchmark('water_cpcm', full=True, combined=True)
    assert len(large['surface_counts']) > 1
    assert len(small['surface_counts']) == 1
    assert abs(small['combined']['errors'][-1]) < 2.e-6
    assert not small['combined']['one_sided']


@pytest.mark.parametrize('suppress', [True, False])
def test_negative_pressure_amplitudes(suppress):
    opts = dict(basis='def2-svp', suppress=suppress)
    td = solve('water_negative', **opts)
    data = hess.analyze(td)
    assert data['pressure']['negative'] > 0
    unit = np.eye(3)[2]
    geom = np.eye(9)[4].reshape(3, 3)

    def evaluate(**delta):
        other = solve('water_negative', **opts, **delta)
        k, score = match(td, 1, other)
        assert score > .99999
        return pressure_td.analyze(other, k+1, gradient='field' not in delta)

    close(_fourth(lambda x: evaluate(delta=x*geom)['gradient'], 5.e-5),
          data['hessian'][1, :, 1], 3.e-5)
    close(_fourth(lambda x: evaluate(field=x*unit)['dipole'], 1.25e-5),
          data['dipole_dipole'][2], 2.e-6)


@pytest.mark.parametrize('name,full', [('H2', False), ('LiH', True), ('HeH+', False)])
def test_stationary_stretch(name, full):
    from benchmarks.pressure_td_stretch import benchmark as stretch

    d = stretch(name, full=full)
    assert d['minimum_overlap'] > .9999
    assert d['triplet_min'] > 0. and d['gradient_max'] < 1.e-8
    assert d['relaxed_curvature'] < d['curvature']
    assert abs(d['distance_error']) < 1.e-7
    assert abs(d['curvature_error']) < 1.e-9
    assert abs(d['dipole_rate_error']) < 1.e-7
    assert abs(d['energy_error']) < 1.e-6
    assert abs(d['gradient_error']) < 1.e-7
    assert abs(d['frequency_error']) < .02
    assert abs(d['ir_error']) < .0001
    if name == 'H2':
        assert d['ir'] < 1.e-14
    else:
        assert d['ir'] > 1.
