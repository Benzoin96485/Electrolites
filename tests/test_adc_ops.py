"""Full-moment EE-ADC(2) absorption and natural circular dichroism."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.adc import radc, uadc
from scipy.spatial.transform import Rotation

from benchmarks.adc_df import RI
from benchmarks.adc_ops import (conventional_blocks, determinant_lines, direct, errors,
                                host_pairs, real_space, reference, solver)
from benchmarks.radc_cvs import CO, reference as rhf
from benchmarks.uadc import reference as uhf
from electrolites import adc_ops, adc_population, ecd, uadc_population


@pytest.fixture(scope='module', params=[0, 1], ids=['RHF', 'UHF'])
def sample(request):
    return solver(reference(request.param), nroots=4)


def test_operator_direction(sample):
    """Compare the population convention and a distinct magnetic AO integral."""
    parent = sample
    analyze = uadc_population.solve if parent.mol.spin else adc_population.solve
    states = analyze(parent, (2, 0))
    dm = np.stack([s.dm_0k.sum(axis=0) for s in states])
    es = parent._adc_es
    before = es.U.copy()
    result = adc_ops.analyze(parent, (2, 0), origin='charge')
    assert result['backend'] == 'cpu' and result['groups'] == ((2,), (0,))
    assert result['reference'] == ('UHF' if parent.mol.spin else 'RHF')
    ref = direct(parent.mol, es.E[[2, 0]], dm, result['origin'])
    for key in ref:
        assert_allclose(result[key], ref[key], rtol=0., atol=1.e-12)
    assert_allclose(result['f_length'], es.P[[2, 0]], atol=1.e-13)
    assert_allclose(result['R_length_cgs'], ecd.AU2CGS_R*ref['R_length'])
    assert np.array_equal(es.U, before)
    # Signed moments follow eigenvector phase. Strengths must not.
    p, view = copy(parent), copy(es)
    p._adc_es = view
    view.U = -es.U
    view.X = tuple(-x for x in es.X) if parent.mol.spin else -es.X
    reverse = adc_ops.analyze(p, (2, 0), origin='charge')
    for key in ('dipole', 'velocity', 'angular_momentum'):
        assert_allclose(reverse[key], -result[key])
    for key in ('f_velocity', 'R_length', 'R_velocity'):
        assert_allclose(reverse[key], result[key])


@pytest.mark.parametrize('charge', [0, 1])
def test_host_density_fit(charge):
    mf, frozen = reference(charge), list(range(5))
    a = (uadc.UADC(mf, frozen=(frozen, frozen)) if charge else radc.RADC(mf, frozen=frozen))
    a = a.density_fit(auxbasis=RI)
    a.method_type, a.approx_trans_moments = 'ee', False
    a.conv_tol, a.tol_residual = 1.e-12, 1.e-7
    a.max_cycle, a.max_space = 120, 80
    a.kernel(nroots=3)
    result = adc_ops.analyze(a)
    energy, density = determinant_lines(mf, fit=True, frozen=frozen)
    expected = direct(mf.mol, energy, density, result['origin'])
    assert max(errors(result, expected).values()) < 1.e-7
    a.with_df = None
    with pytest.raises(ValueError, match='density fitting'):
        adc_ops.analyze(a)


@pytest.mark.parametrize('charge', [0, 1])
def test_determinants_and_circular_polarizations(charge):
    mf, frozen = reference(charge), tuple(range(5))
    e, dm = determinant_lines(mf, frozen=frozen)
    result = adc_ops.analyze(solver(mf, frozen=frozen), semiclassical=True)
    expected = direct(mf.mol, e, dm, result['origin'])
    assert max(errors(result, expected).values()) < 1.e-8
    grid = real_space(mf.mol, e[0], dm[0], result['origin'])
    for key, value in grid.items():
        assert result[key][0] == pytest.approx(value, abs=3.e-8)
    assert abs(grid['R_velocity']) > 1.e-3
    assert abs(grid['R_velocity']-grid['R_semiclassical']) > 1.e-8
    assert np.all(abs(result['df_semiclassical']) <= result['f_semiclassical'])


def test_translation_of_gauge_origin(sample):
    a = np.array([2.4, -1.8, .33])
    left = adc_ops.analyze(sample, semiclassical=True)
    right = adc_ops.analyze(sample, origin=left['origin']+a, semiclassical=True)
    for key in ('dipole', 'velocity', 'f_length', 'f_velocity', 'R_velocity',
                'f_second_velocity', 'f_adjusted', 'adjusted_origin',
                'R_semiclassical', 'f_semiclassical'):
        assert_allclose(right[key], left[key], atol=2.e-10, rtol=0.)
    shift = np.cross(a, left['velocity'])
    assert_allclose(right['angular_momentum'], left['angular_momentum']-shift, atol=2.e-12)
    delta = -.5*(left['dipole']*shift).sum(axis=1)
    assert_allclose(right['R_length']-left['R_length'], delta, atol=1.e-12)
    assert max(abs(delta)) > 1.e-4
    assert max(abs(left['f_second_length']-right['f_second_length'])) > 1.e-7


@pytest.mark.parametrize('mirror', [False, True])
def test_rotations_and_enantiomers(sample, mirror):
    rot = Rotation.from_rotvec([.37, .68, -.21]).as_matrix()
    parity = -1. if mirror else 1.
    rot[1] *= parity
    mf = reference(sample.mol.charge, rotation=rot, shift=[.7, -.46, -.9])
    left = adc_ops.analyze(sample, semiclassical=True)
    right = adc_ops.analyze(solver(mf, nroots=4), semiclassical=True)
    for key in ('energy', 'f_velocity', 'f_length', 'f_adjusted', 'f_second_velocity',
                'f_second_length', 'f_semiclassical'):
        assert_allclose(left[key], right[key], atol=3.e-8, rtol=0.)
    for key in ('R_length', 'R_velocity', 'R_semiclassical', 'df_semiclassical'):
        assert_allclose(left[key], parity*right[key], atol=3.e-8, rtol=0.)
    phase = np.sign((right['dipole']*(left['dipole'] @ rot.T)).sum(axis=1))
    for key in ('dipole', 'velocity', 'angular_momentum'):
        factor = parity if key == 'angular_momentum' else 1.
        assert_allclose(phase[:, None]*right[key], factor*left[key] @ rot.T,
                        atol=3.e-8, rtol=0.)


@pytest.mark.parametrize('build', [rhf, uhf])
def test_achiral(build):
    a = solver(build(), nroots=3)
    result = adc_ops.analyze(a, semiclassical=True)
    for key in ('R_length', 'R_velocity', 'R_semiclassical'):
        assert_allclose(result[key], 0., atol=2.e-10)
    assert max(abs(result['f_length'])) > 1.e-4


def test_co_group_invariance():
    """Deliberately non-orthogonal basis changes of the first pi pair."""
    p = solver(rhf(CO), nroots=4)
    es = p._adc_es
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.analyze(p, (1,))
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.analyze(p, (0,), group_degenerate=True)
    opts = dict(group_degenerate=True, semiclassical=True, origin=(.7, -.3, 1.5))
    x = adc_ops.analyze(p, (1, 0), **opts)
    assert x['groups'] == ((0, 1),) and 'dipole' not in x and 'angular_momentum' not in x
    assert x['f_length'][0] == pytest.approx(.0546424052, abs=1.e-8)
    tensor = x['f_length_tensor'][0]
    assert_allclose(tensor, np.diag([1.5, 1.5, 0.])*x['f_length'][0], atol=1.e-10)
    es.U[:, :2] = es.U[:, :2] @ np.array([[.76, -.36], [.39, .96]])
    es.P, es.X = es.get_properties(4)
    y = adc_ops.analyze(p, (0, 1), **opts)
    for k in x:
        if k.startswith(('f_', 'df_', 'R_')) or k == 'adjusted_origin':
            assert_allclose(y[k], x[k], atol=1.e-9, rtol=0.)
    es.U[:, 1] = es.U[:, 0]
    es.P, es.X = es.get_properties(4)
    with pytest.raises(ValueError, match='dependent'):
        adc_ops.analyze(p, (0, 1), **opts)


def test_even_hydrogen_line():
    """A dark electric dipole can have nonzero plane-wave absorption."""
    mf = rhf('H 0 0 0; H 0 0 .74', '6-31g')
    x = adc_ops.analyze(solver(mf, nroots=4), (1,), semiclassical=True)
    assert max(x['f_length'][0], x['f_velocity'][0], x['f_magnetic'][0]) < 1.e-20
    assert x['f_quadrupole_velocity'][0] > 7.e-8
    e, dm = determinant_lines(mf, 2)
    r = real_space(mf.mol, e[1], dm[1], x['origin'])
    for key in ('f_second_velocity', 'f_semiclassical'):
        assert x[key][0] == pytest.approx(r[key], abs=1.e-13)


def test_packed_integrals_for_large_basis_control():
    mf = reference()
    adc = radc.RADC(mf, frozen=[0, 3, 10])
    blocks = conventional_blocks(adc, host_pairs(mf), np)
    c = adc.mo_coeff
    full = np.einsum('pqrs,pi,qj,rk,sl->ijkl', mf.mol.intor('int2e'), c, c, c, c,
                     optimize=True)
    slices = {'o': slice(0, adc._nocc), 'v': slice(adc._nocc, None)}
    for key in ('oooo', 'ovoo', 'oovv', 'ovvo', 'ovvv', 'vvvv'):
        expected = full[tuple(slices[k] for k in key)]
        if key == 'vvvv':
            expected = expected.transpose(0, 2, 1, 3).reshape((adc._nvir**2,)*2)
        assert_allclose(getattr(blocks, key), expected, atol=2.e-13, rtol=0.)


def test_linear_and_spectrum(sample):
    result = adc_ops.analyze(sample, semiclassical=True)
    for gauge, name, power in (('length', 'dipole', 1), ('velocity', 'velocity', -1)):
        cart = np.array([adc_ops.polarized(result, x, gauge=gauge) for x in np.eye(3)])
        assert_allclose(cart.mean(axis=0), result['f_'+gauge], atol=1.e-13)
        axis = np.array([.6, .8, 0.])
        value = 2*result['energy']**power*(result[name] @ axis)**2
        assert_allclose(adc_ops.polarized(result, 1.e300*axis, gauge=gauge), value)
    grid = np.linspace(0., 25., 3001)
    for model, key in (('dipole', 'f_length'), ('semiclassical', 'f_semiclassical')):
        y = adc_ops.spectrum(result, grid, fwhm_ev=.2, model=model)
        assert np.trapezoid(y, grid) == pytest.approx(sum(result[key]), abs=1.e-10)
    for gauge in ('length', 'velocity', 'semiclassical'):
        y = ecd.spectrum(result, grid[1:], sigma_ev=.1, gauge=gauge)
        assert np.trapezoid(y/grid[1:], grid[1:])*22.94 == pytest.approx(
            sum(result['R_'+gauge+'_cgs']), abs=1.e-9)
    dipole = adc_ops.analyze(sample, (0,), multipoles=False)
    assert 'f_length' in dipole and 'R_length' not in dipole
    assert 'R_semiclassical' not in dipole


def test_reject_inputs(sample):
    for polar in (0, [0, 0, 0], [np.inf, 0, 1], [1., 0., 1j]):
        with pytest.raises(ValueError, match='polarization'):
            adc_ops.polarized({}, polar)
    with pytest.raises(ValueError, match='gauge'):
        adc_ops.polarized({}, [1., 0., 0.], gauge='both')
    for kwargs in (dict(origin=[0., 0., np.nan]), dict(semiclassical=1), dict(multipoles=None),
                   dict(semiclassical=True, angular_points=7), dict(indices=[1, 1]),
                   dict(indices=[]), dict(indices=[-1]), dict(degeneracy_tol=-1.)):
        with pytest.raises(ValueError):
            adc_ops.analyze(sample, **kwargs)
    p, es = copy(sample), copy(sample._adc_es)
    p._adc_es = es
    es.approx_trans_moments = True
    with pytest.raises(ValueError, match='approx_trans_moments'):
        adc_ops.analyze(p)
    es.approx_trans_moments = False
    es.E = -es.E
    with pytest.raises(ValueError, match='positive'):
        adc_ops.analyze(p)
    es.E = -es.E
    es.P = es.P+.2
    with pytest.raises(ValueError, match='strengths'):
        adc_ops.analyze(p)
    es.P = sample._adc_es.P
    es.tol_residual = 1.e-20
    with pytest.raises(RuntimeError, match='residual'):
        adc_ops.analyze(p)


def test_scope():
    m = rhf()
    a = radc.RADC(m)
    with pytest.raises(RuntimeError, match='first'):
        adc_ops.analyze(a)
    a.method_type = 'ip'
    a.kernel(nroots=2)
    with pytest.raises(NotImplementedError, match='neutral'):
        adc_ops.analyze(a)
    b = solver(m)
    b._scf.with_x2c = object()
    with pytest.raises(NotImplementedError, match='nonrelativistic'):
        adc_ops.analyze(b)
