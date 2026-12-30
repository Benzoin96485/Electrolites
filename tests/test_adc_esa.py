"""Independent checks of ordered EE-ADC(2) excited-state transition densities."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.adc import radc, uadc

from benchmarks.adc_df import RI
from benchmarks.adc_esa import ORIGIN, determinant_errors, ordered
from benchmarks.adc_ops import real_space, reference, solver
from benchmarks.radc_cvs import reference as rhf
from electrolites import adc_ops, ecd


@pytest.fixture(scope='module', params=[0, 1], ids=['RHF', 'UHF'])
def sample(request):
    return solver(reference(request.param), nroots=4)


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('fit', [False, True])
def test_explicit_states(charge, fit):
    mf, frozen = reference(charge), list(range(5))
    if fit:
        a = (uadc.UADC(mf, frozen=(frozen, frozen)) if charge else radc.RADC(mf, frozen=frozen))
        a = a.density_fit(auxbasis=RI)
        a.method_type, a.approx_trans_moments = 'ee', False
        a.conv_tol, a.tol_residual = 1.e-12, 1.e-7
        a.max_cycle, a.max_space = 120, 80
        a.kernel(nroots=4)
    else:
        a = solver(mf, 4, frozen=frozen)
    result = adc_ops.transient(a, 'all', origin=ORIGIN, return_density=True, semiclassical=True)
    errors, subtraction = determinant_errors(mf, result, fit=fit, frozen=frozen)
    assert max(errors.values()) < 3.e-7, errors
    assert subtraction > 1.e-6
    # A separate current integral on a real-space grid tests the signs
    # of the two circular polarizations and both even and odd operators.
    data = real_space(mf.mol, result['energy'][0], result['transition_density'][0], ORIGIN)
    for key, value in data.items():
        assert_allclose(result[key][0], value, atol=1.e-7, rtol=0.)
    if fit:
        a.with_df = None
        with pytest.raises(ValueError, match='density fitting'):
            adc_ops.transient(a)


@pytest.mark.parametrize('charge', [0, 1])
def test_spin_components_and_reversal(charge):
    mf, f = reference(charge), tuple(range(5))
    a = solver(mf, 4, frozen=f)
    z = ordered(mf, [(0, 3), (3, 0)], 4, frozen=f)
    d = adc_ops.transition_density(a, 0, 3, spin_resolved=True)
    rev = adc_ops.transition_density(a, 3, 0, spin_resolved=True)
    sign = np.sign((z.state_pairs[:, 0]*d).sum())
    assert_allclose(sign*d, z.state_pairs[:, 0], atol=1.e-9)
    assert_allclose(sign*rev, z.state_pairs[:, 1], atol=1.e-9)
    assert_allclose(rev, d.swapaxes(-1, -2), atol=2.e-13)
    assert np.linalg.norm(rev-d) > .01
    assert_allclose(np.einsum('spq,qp->s', d, mf.get_ovlp()), 0., atol=1.e-13)
    assert_allclose(d.sum(axis=0), adc_ops.transition_density(a, 0, 3), atol=2.e-13)


def test_gauge_and_spectra(sample):
    es = sample._adc_es
    before = es.U.copy()
    x = adc_ops.transient(sample, return_density=True, semiclassical=True, origin=ORIGIN)
    y = adc_ops.transient(sample, initial=0, origin=(-.7, 1.2, -.3), semiclassical=True)
    assert np.array_equal(es.U, before)
    assert x['reference'] == ('UHF' if sample.mol.spin else 'RHF')
    assert x['backend'] == 'cpu' and tuple(x['final']) == (1, 2, 3)
    assert x['initial_groups'] == ((0,),)*3
    assert np.array_equal(x['initial'], np.zeros(3))
    for key in ('energy', 'f_length', 'f_velocity', 'f_second_velocity', 'R_velocity',
                'f_semiclassical', 'df_semiclassical', 'R_semiclassical'):
        assert_allclose(x[key], y[key], atol=1.e-11)
    dm = x['transition_density']
    with es.mol.with_common_orig(x['origin']):
        m = es.mol.intor('int1e_cg_irxp', comp=3)
        assert_allclose(np.einsum('xpq,nqp->nx', m, dm), x['angular_momentum'], atol=1.e-12)
    for gauge in ('length', 'velocity'):
        axis = np.array([adc_ops.polarized(x, p, gauge=gauge) for p in np.eye(3)])
        assert_allclose(axis.mean(axis=0), x['f_'+gauge], atol=1.e-13)
        grid = np.linspace(-1., 20., 3001)
        f = adc_ops.spectrum(x, grid, gauge=gauge, fwhm_ev=.1)
        assert_allclose(f.sum()*(grid[1]-grid[0]), x['f_'+gauge].sum(), atol=1.e-11)
    assert_allclose(x['R_length_cgs'], ecd.AU2CGS_R*x['R_length'], atol=1.e-13)
    single = adc_ops.transient(sample, 0, indices=[2, 0])
    assert tuple(single['final']) == (2,)
    assert_allclose(single['f_velocity'], x['f_velocity'][1], atol=1.e-12)


def test_phases_and_order(sample):
    old = sample._adc_es
    x = adc_ops.transient(sample, 'all', return_density=True, semiclassical=True)
    signs = np.array([-1., 1., -1., 1.])
    perm = np.array([2, 0, 3, 1])
    p = copy(sample)
    new = p._adc_es = copy(old)
    new.U = (old.U*signs)[:, perm]
    new.E, new.P = old.E[perm], old.P[perm]

    def transform(t):
        return (t*signs[:, None, None])[perm]

    new.X = tuple(map(transform, old.X)) if p.mol.spin else transform(old.X)
    y = adc_ops.transient(p, 'all', return_density=True, semiclassical=True)
    for k in ('initial', 'final'):
        np.testing.assert_array_equal(perm[y[k]], x[k])
    phase = signs[x['initial']]*signs[x['final']]
    assert_allclose(y['transition_density'], phase[:, None, None]*x['transition_density'])
    for key in ('dipole', 'velocity', 'angular_momentum'):
        assert_allclose(y[key], phase[:, None]*x[key], atol=1.e-13)
    for key in x:
        if key.startswith(('f_', 'df_', 'R_')):
            assert_allclose(x[key], y[key], atol=1.e-11)


def test_mirror(sample):
    mf = reference(sample.mol.charge, rotation=np.diag([1., -1., 1.]))
    mirror = solver(mf, nroots=4)
    x, y = [adc_ops.transient(p, 'all', semiclassical=True) for p in (sample, mirror)]
    assert abs(x['R_velocity']).max() > 1.e-3
    for k in ('f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical'):
        assert_allclose(x[k], y[k], atol=1.e-7, rtol=0.)
    for k in ('R_length', 'R_velocity', 'R_semiclassical', 'df_semiclassical'):
        assert_allclose(x[k], -y[k], atol=1.e-7, rtol=0.)


def _pair_in_basis(parent, vectors, i, j):
    """Isolate two fixed eigenvectors to reconstruct grouped intensities."""
    p = copy(parent)
    es = p._adc_es = copy(parent._adc_es)
    es.U = vectors[:, [i, j]].copy()
    es.E = es.E[[i, j]]
    es.P, es.X = es.get_properties(2)
    return adc_ops.transient(p, origin=ORIGIN, multipoles=False)


@pytest.mark.parametrize('unrestricted', [False, True])
def test_initial_and_final_manifolds(unrestricted):
    mf = rhf('Li 0 0 0; H 0 0 1.6', '6-31g')
    if unrestricted:
        # Closed-shell limit via UHF. Both pi partners occur in each spin channel.
        parent = solver(mf.to_uhf(), nroots=8)
        initial, final = (2, 3), (4, 5)
    else:
        parent = solver(mf, nroots=6)
        initial, final = (1, 2), (4, 5)
    es = parent._adc_es
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.transient(parent)
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.transient(parent, initial[0], indices=initial+final[:1], group_degenerate=True)
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.transition_density(parent, 0, initial[0])
    options = dict(group_degenerate=True, semiclassical=True, origin=ORIGIN)
    a = adc_ops.transient(parent, 'all', **options)
    assert 'dipole' not in a and 'angular_momentum' not in a
    groups = list(zip(a['initial_groups'], a['final_groups']))
    assert (initial, final) in groups
    # Reconstruct the initial mean and final sum without any group collapse.
    vectors = es.U.copy()
    if not unrestricted:
        o, v = es._nocc, es._nvir
        for g in (initial, final):
            col = vectors[:, g]
            d = col[o*v:].reshape(o, o, v, v, 2)
            gram = col.T @ col - .5*np.einsum('ijabk,ijbal->kl', d, d)
            vectors[:, g] = col @ np.linalg.inv(np.linalg.cholesky(gram).T)
    for left, right in (((0,), initial), (initial, final), (initial, (6,) if unrestricted else (3,))):
        rows = [_pair_in_basis(parent, vectors, i, j) for i in left for j in right]
        n = groups.index((left, right))
        for key in ('f_length', 'f_velocity', 'f_length_tensor', 'f_velocity_tensor'):
            assert_allclose(a[key][n], sum(x[key][0] for x in rows)/len(left), atol=2.e-10)
    # Rotate both manifolds, even using a nonorthogonal normalized set for RADC.
    for g, angle in zip((initial, final), (.43, -.75)):
        s, c = np.sin(angle), np.cos(angle)
        change = np.array([[c, -s], [s, c]])
        if not unrestricted:
            change[0, 1] += .21
        es.U[:, g] = es.U[:, g] @ change
    es.P, es.X = es.get_properties(len(es.E))
    b = adc_ops.transient(parent, 'all', **options)
    assert list(zip(b['initial_groups'], b['final_groups'])) == groups
    for key in a:
        if key.startswith(('f_', 'R_', 'df_')):
            assert_allclose(b[key], a[key], atol=3.e-9, rtol=0.)
    for root in initial:
        c = adc_ops.transient(parent, root, indices=initial+final, **options)
        assert_allclose(c['f_length'][0], a['f_length'][groups.index((initial, final))], atol=1.e-10)
    if not unrestricted:
        es.U[:, initial[0]] = es.U[:, initial[1]]
        es.P, es.X = es.get_properties(len(es.E))
        with pytest.raises(ValueError, match='dependent'):
            adc_ops.transient(parent, initial[1], **options)


def test_controls(sample):
    for kwargs in ({'initial': -1}, {'initial': 4}, {'initial': 3}, {'initial': False},
                   {'initial': 'All'}, {'indices': [0, 0]}, {'indices': [2, 3]},
                   {'degeneracy_tol': np.nan}, {'group_degenerate': 1},
                   {'return_density': 'yes'}, {'group_degenerate': True, 'return_density': True}):
        with pytest.raises(ValueError):
            adc_ops.transient(sample, **kwargs)
    with pytest.raises(ValueError):
        adc_ops.transition_density(sample, 0, 0)
    with pytest.raises(ValueError):
        adc_ops.transition_density(sample, 0, 1, spin_resolved=1)
    p = copy(sample)
    es = p._adc_es = copy(sample._adc_es)
    es.approx_trans_moments = True
    with pytest.raises(ValueError, match='approx_trans_moments'):
        adc_ops.transient(p)
    es.approx_trans_moments = False
    es.E = es.E+.01
    with pytest.raises(RuntimeError, match='residual'):
        adc_ops.transient(p)


def test_restricted_pair_symmetry():
    p = solver(reference(), 3)
    es = p._adc_es
    o, v = es._nocc, es._nvir
    d = es.U[o*v:, 0].reshape(o, o, v, v)
    d[0, 1, 0, 1] += .001
    es.P, es.X = es.get_properties(3)
    # Test the symmetry guard separately from the CPU residual check.
    es.conv = np.ones(3, dtype=bool)
    with pytest.raises(ValueError, match='pair symmetry'):
        adc_ops.transient(p)
