"""Static pressure response, physical roots and fixed-geometry pressure slopes."""
import json

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import pressure_td_orca as orca
from benchmarks.pressure_td import benchmark, explicit, match, solve
from electrolites import pressure, pressure_td


def close(a, b, tol=2.e-9):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol)


def test_native_controls():
    data = json.loads(orca.DATA.read_text())
    assert orca.validate(data) == {'reject-moist': 36, 'reject-keyword': 16, 'reject-disabled': 12,
                                   'vacuum': 12, 'cpcm': 4, 'cpcm-matched': 8, 'scf': 14,
                                   'vacuum-z': 6, 'vacuum-displaced': 72,
                                   'vacuum-rtol': 18, 'vacuum-etol': 17, 'nonconvergence': 1}
    for mode in ('tda', 'full'):
        controls = data['cases']
        sp = controls[f'plain_c-{mode}-sp']
        grad = controls[f'plain_c-{mode}-grad']
        assert abs(sp['excitation'][0]-grad['excitation'][0]) > .001
        close(grad['gradient'], controls[f'plain_c_True-{mode}-grad']['gradient'], 1.e-7)
        vacuum = controls[f'water_vacuum-{mode}-grad']
        td = solve('water_pv_only', basis='def2-svp', full=mode == 'full', nstates=5)
        close(td.e, vacuum['excitation'], 5.e-8)
        root = pressure_td.analyze(td)
        gradient = root['gradient']-root['pressure']['pv_gradient']
        # The independent target is the energy derivative. Tightening
        # both convergence thresholds reduces the native force discrepancy.
        numeric = orca.force(data, mode)
        close(gradient, numeric, 5.e-9)
        tight = abs(numeric-controls[f'tight-{mode}-grad']['gradient']).max()
        ordinary = abs(numeric-vacuum['gradient']).max()
        assert tight < ordinary/10.
    # In the five-root CIS run the printed residual tracks the largest
    # *squared* norm, not the Euclidean norm of the first eigenvector.
    cis = controls['z12-tda-grad']
    assert 1.e-6 < cis['residual'][0] < 2.e-6
    close(max(cis['residual'])**2, cis['reported'], 5.e-13)
    for name in ('e16', 'r16'):
        close(controls[name+'-tda-grad']['gradient'], cis['gradient'], 1.e-10)
    assert controls['tight-tda-grad']['residual'][0] < 1.1e-7


@pytest.mark.parametrize('suppress', [True, False])
def test_trace_third_derivative(suppress):
    lo, hi = pressure.TRACE_WINDOW
    # Include both signs, on the plateau and inside the smooth transition.
    f = hi*np.array([-.83, -.49, -.27, .28, .57, .78, 2.1, -3.])
    h = hi*2.e-5
    target = pressure._reciprocal(f, suppress, third=True)[3]

    def second(k):
        return pressure._reciprocal(f+k*h, suppress)[2]

    value = (8*(second(1)-second(-1))-(second(2)-second(-2)))/(12*h)
    np.testing.assert_allclose(target*hi**4, value*hi**4, atol=2.e-7, rtol=2.e-8)
    close(pressure._reciprocal(np.array([-lo/2, 0., lo]), suppress, third=True), 0., 0.)


def test_cubic_density_source_and_batch():
    td = solve('water_rhf')
    field = td._field
    d = field.dm
    model = field.model
    rng = np.random.default_rng(431)
    a, b, c = rng.normal(size=(3, *d.shape))
    h = 2.e-5
    close(field.response(np.array([a, b])), model.response(d, np.array([a, b])), 1.e-11)
    close(field.response(a-a.T), 0., 1.e-14)
    close(field.third(a), field.third(a.T))
    expected = (field.third(a)*b).sum()
    assert abs(expected) > 1.e-5

    def shifted(t):
        return (a*model.response(d+t*(b+b.T)*.5, a[None])[0]).sum()

    actual = (8*(shifted(h)-shifted(-h))-(shifted(2*h)-shifted(-2*h)))/(12*h)
    close(expected, actual)
    # Mixed symmetric trilinear derivative by polarization in two directions.
    left = ((field.third(a+b)-field.third(a-b))*c).sum()
    right = ((field.third(a+c)-field.third(a-c))*b).sum()
    close(left, right, 1.e-12)


@pytest.mark.parametrize('name, options', [
    ('water_rhf_pv', {}), ('water_cpcm', dict(full=True)),
    ('water_rhf', dict(full=True, triplet=True, surface='SWIG')),
    ('water_pbe', dict(triplet=True, surface='DROP', xc='tpssh')),
    ('water_pbe', dict(solvent='opt', full=True)),
    ('nh2_uhf', dict(surface='DROP', full=True)),
    ('nh2_uhf', dict(solvent='opt', full=True, xc='cam-b3lyp')),
    ('nh2_pbe0', dict(solvent='eq')),
    ('nh2_pbe0', dict(full=True, xc='tpss', surface='SWIG')),
])
def test_signed_spin_matrices(name, options):
    result = solve(name, **options)
    assert explicit(result) < 2.e-9
    for state in (1, 2):
        d = pressure_td.analyze(result, state)
        q = pressure_td.analyze(result, state, gradient=False)
        assert 'gradient' not in q and 'gradient' not in q['pressure']
        close(d['dipole'], q['dipole'])
        close(d['density'], q['density'])
        s = result.mol.intor_symmetric('int1e_ovlp')
        close(np.einsum('ij,...ji->...', s, d['difference']), 0.)
        close(d['gradient'].sum(axis=0), 0.)
        assert d['root_residual'] < 1.e-8 and d['orbital_residual'] < 2.e-8
        assert d['backend'] == 'cpu' and result.tda != options.get('full', False)
        assert (d.get('cpcm') is None) == (result._field.pcm is None)
        if result.singlet is False:
            close(d['pressure']['d_transition'], 0., 0.)
            close(result.oscillator_strength(), 0., 0.)
        else:
            assert max(result.oscillator_strength()) > 1.e-5
        p = d['pressure']
        close(p['d_ground']+p['d_excitation'], p['d_gostshyp'])
        close(p['gradient'], p['pv_gradient']+p['gostshyp_gradient'])
        if 'cpcm' in d:
            close(d['cpcm']['coupling'], q['cpcm']['coupling'])


@pytest.mark.parametrize('name, options', [
    ('water_rhf_pv', dict(full=True)), ('water_cpcm', dict(triplet=True)),
    ('nh2_uhf', dict(full=True, solvent='opt', surface='SWIG', state=2)),
    ('water_pv_only', dict(full=True, solvent='eq')),
])
def test_displaced_energies(name, options):
    x = benchmark(name, fd='direction', **options)
    assert x['minimum_overlap'] > .9999
    for term, errors in x['errors'].items():
        assert max(errors[-1]) < (5.e-8 if term in ('field', 'geometry') else 2.e-9)


@pytest.mark.parametrize('suppress', [False, True])
def test_negative_pressure_trace(suppress):
    args = dict(basis='def2-svp', suppress=suppress)
    td = solve('water_negative', **args)
    d = pressure_td.analyze(td)
    assert d['pressure']['negative'] == 5
    assert d['pressure']['suppress_negative'] is suppress
    h = .001
    roots = [solve('water_negative', dg=k*h, **args) for k in (1, -1)]
    e = [r.e[match(td, 1, r)[0]] for r in roots]
    close((e[0]-e[1])/(2*h), d['pressure']['d_excitation'], 1.e-7)


def test_mixed_path():
    opts = dict(full=True, solvent='opt')
    td = solve('water_rhf_pv', **opts)
    d = pressure_td.analyze(td)
    rates = dict(gostshyp=.75, pv=.3, static=-.45, optical=.15)
    expected = pressure_td.slopes(d, **rates)
    h = .001
    values = []
    for x in (h, -h):
        other = solve('water_rhf_pv', **opts, dg=x*.75, dv=x*.3, ds=-x*.45, do=x*.15)
        energy = other.e[match(td, 1, other)[0]]
        values.append(np.array([other._scf_energy, energy, other._scf_energy+energy]))
    close((values[0]-values[1])/(2*h), [expected[k] for k in ('ground', 'excitation', 'total')])
    with pytest.raises(ValueError):
        pressure_td.slopes(d, static=np.nan)
    with pytest.raises(ValueError):
        pressure_td.slopes(pressure_td.analyze(solve('water_cpcm', solvent='eq')), optical=.1)


def test_no_reuse_of_stale_reference():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.', basis='sto-3g', verbose=0)
    base = scf.RHF(mol)
    with pytest.raises(TypeError):
        pressure_td.solve(base)
    mf = pressure.attach(base, 1., lebedev_order=11)
    with pytest.raises(ValueError, match='converge'):
        pressure_td.solve(mf)
    mf.run()
    with pytest.raises(NotImplementedError):
        mf.TDA()
    with pytest.raises(MemoryError):
        pressure_td.solve(mf, max_memory=1.e-8)
    for args in (dict(nstates=True), dict(nstates=2), dict(tda=1), dict(singlet=0),
                 dict(optical=2.), dict(equilibrium=True), dict(block_size=0)):
        with pytest.raises(ValueError):
            pressure_td.solve(mf, **args)
    td = pressure_td.solve(mf)
    for i in (0, True, 2):
        with pytest.raises(ValueError):
            pressure_td.kernel(td, i)
    mf.with_pressure.pv = 2.
    with pytest.raises(ValueError, match='stale'):
        pressure_td.solve(mf)
    with pytest.raises(ValueError, match='stale'):
        pressure_td.kernel(td)
    mf.with_pressure.pv = 0.
    mf.with_pressure.reset()
    with pytest.raises(ValueError, match='stale'):
        pressure_td.solve(mf)
    with pytest.raises(ValueError, match='stale'):
        td.transition_dipole()


def test_hidden_neighbor_and_solvent_change():
    td = solve('water_cpcm', nstates=1)
    assert len(td.e) == len(td.xy) == 1
    with pytest.raises(ValueError, match='isolated'):
        pressure_td.analyze(td, min_gap=.25)
    td._original._scf.with_solvent.eps = 5.
    with pytest.raises(ValueError, match='stale'):
        pressure_td.analyze(td)


@pytest.mark.parametrize('solvent,eps,n', [('MCH', 2.311, 1.546), ('ACN', 45.87, 1.446)])
def test_tait(solvent, eps, n):
    # Upper endpoints in Pausch SI, Tables 3 and 5.
    high = pressure_td.tait(solvent, .600)
    assert high['static_extrapolated'] and high['optical_extrapolated']
    close(high['eps'], eps, .005 if solvent == 'ACN' else .0005)
    close(np.sqrt(high['optical']), n, .0005)
    target = pressure_td.tait(solvent, .425)
    assert target['static_extrapolated'] and target['optical_extrapolated'] == (solvent == 'ACN')
    h = 1.e-6
    for value, derivative in (('eps', 'static_slope'), ('optical', 'optical_slope')):
        a, b = [pressure_td.tait(solvent, .425+x)[value] for x in (h, -h)]
        close((a-b)/(2*h), target[derivative], 1.e-8)
    with pytest.raises(ValueError):
        pressure_td.tait('other', .3)
    for bad in (None, 0., .6001, np.nan, False):
        with pytest.raises(ValueError):
            pressure_td.tait(solvent, bad)


@pytest.mark.parametrize('solvent,eq', [('ACN', True), ('MCH', False)])
def test_tait_full_response(solvent, eq):
    def at(p):
        model = pressure_td.tait(solvent, p)
        result = solve('water_rhf_pv', solvent='eq' if eq else 'opt', full=True,
                       dg=p-50., dv=p-5., ds=model['eps']-8., do=model['optical']-1.9)
        return model, result

    p, h = .25, .0005
    m, td = at(p)
    slopes = pressure_td.slopes(pressure_td.analyze(td), static=m['static_slope'],
                                optical=0. if eq else m['optical_slope'])

    def energies(x):
        _, b = at(x)
        e = b.e[match(td, 1, b)[0]]
        return np.array([e, b._scf_energy+e])

    a, b = [(energies(p+x)-energies(p-x))/(2*x) for x in (h, h/2)]
    close((4*b-a)/3, [slopes['excitation'], slopes['total']], 5.e-9)
