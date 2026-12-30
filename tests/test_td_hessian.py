"""Signed TDHF/TDDFT curvatures, independent reoptimization and analytic controls."""
from copy import copy

import numpy as np
import pytest
from pyscf.dft import libxc
from scipy.linalg import eig

from benchmarks import td_hessian_orca as orca
from benchmarks.td_hessian import benchmark
from benchmarks.td_single_channel import benchmark as primitives
from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_response import ORIGIN, reference
from benchmarks.triplet_cpcm import solve
from electrolites import _td_resolvent, multipole, td_hessian, td_response, tda_hessian, tda_response


@pytest.mark.parametrize('n,k', [(1, 0), (3, 0), (7, 3), (12, 11)])
def test_signed_bordered_equations(n, k):
    """Check a nonsquared, indefinite generalized eigenproblem and a bordered solve."""
    rng = np.random.default_rng(7411+n)
    p, q = rng.normal(size=(2, n, n))
    p, q = p.T @ p+.2*np.eye(n), q.T @ q+.4*np.eye(n)
    a, b = (p+q)/2, (p-q)/2
    h = np.block([[a, b], [b, a]])
    eta = np.diag(np.repeat([1., -1.], n))
    e, vectors = eig(h, eta)
    assert np.max(abs(e.imag)) < 1.e-11
    index = e.real.argsort()[n+k]
    u = vectors[:, index].real
    u /= np.sqrt(u @ eta @ u)
    w = e[index].real
    r = rng.normal(size=(5, 2*n))
    ts = _td_resolvent.Spectrum(a, b, w, u[:n], u[n:], 1.e-6, 1.e-9)
    assert ts.rank == k and abs(ts.gap-min(abs(np.delete(e, index)-w))) < 1.e-11
    dx, dy, dw, residual = ts.solve(r[:, :n], r[:, n:])
    z = eta @ u[:, None]
    bordered = np.block([[h-w*eta, -z], [z.T, np.zeros((1, 1))]])
    exact = np.linalg.solve(bordered, np.vstack((-r.T, np.zeros((1, len(r)))))).T
    assert residual < 1.e-10
    np.testing.assert_allclose(np.column_stack([dx, dy, dw]), exact, rtol=1.e-10, atol=1.e-10)
    if n == 1:
        assert np.linalg.norm(dx)+np.linalg.norm(dy) > .01


@pytest.mark.parametrize('a,b,match', [
    ([1., 1.], [0., 0.], 'insufficiently isolated'),
    ([1., .3], [0., .5], 'positive definite'),
    ([1., .3], [0., -.5], 'nonpositive'),
    ([1., 2.], [0., 2.], 'positive definite')])
def test_unreturned_instability_and_degeneracy(a, b, match):
    with pytest.raises(ValueError, match=match):
        _td_resolvent.Spectrum(np.diag(a), np.diag(b), 1., np.array([1., 0.]), np.zeros(2),
                               1.e-6, 1.e-8)


@pytest.mark.parametrize('z,alpha,r', [(1, .8, 1.4), (2, 1.6, 1.8), (2, 1.6, 2.6)])
def test_one_pair(z, alpha, r):
    rows = list(primitives(z, alpha, r))
    assert len(rows) == 2
    assert rows[0]['stable'] and rows[1]['stable'] == (r < 2.)
    for row in rows:
        if row['stable']:
            assert max(row['errors'].values()) < 2.e-9
    if r == 1.8:
        # The partner by itself contributes more than the final curvature.
        x = rows[1]['reference']
        assert x['negative'] < -.66 and .35 < x['curvature'] < .36


@pytest.mark.parametrize('case,point', [
    ('hf-s1-vac', False), ('hf-s2-opt', True), ('hf-t1-eq', False), ('lda-s1-opt', False),
    ('pbe-t1-eq', True), ('pbe0-s1-opt', False), ('cam-t1-vac', False), ('tpss-s1-eq', True)])
def test_signed_displacements(case, point):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    row = benchmark(case, point=point, fd='axis')
    checks = row['checks']
    assert row['residual'] < 1.e-8 and row['block_error'] < 1.e-8
    assert checks['overlap'] > .999 and checks['reoptimizations'] == 12
    assert max(checks[k] for k in ('gradient', 'moment', 'force', 'multipoles')) < 1.e-6
    assert checks['nuclear_energy'] < 5.e-6 and checks['electric_energy'] < 5.e-5


def test_refinement_phase_identity_and_missing_neighbors():
    make, state = reference('hf-s2-opt', point=True)
    td = make(tda=False)
    expected = td_hessian.analyze(td, state)
    subset = copy(td)
    subset.e = td.e[[state-1]]
    subset.nstates = 1
    subset.converged = [True]
    theta = 1.e-6
    x, y = [np.sin(theta)*a-np.cos(theta)*b for a, b in zip(*td.xy[:2])]
    subset.xy = [(x, y)]
    backup = (x.copy(), y.copy())
    result = td_hessian.analyze(subset, root_tol=1.e-6)
    assert result['root_number'] == state and result['state'] == 1
    assert result['input_root_residual'] > 1.e-9 and result['root_residual'] < 1.e-11
    for key in ('gradient', 'hessian', 'separation', 'excitation'):
        np.testing.assert_allclose(result[key], expected[key], rtol=0., atol=1.e-11)
    for old, new in zip(backup, subset.xy[0]):
        np.testing.assert_array_equal(old, new)
    with pytest.raises(RuntimeError, match='residual'):
        td_hessian.kernel(subset, root_tol=1.e-10)
    with pytest.raises(ValueError, match='isolated'):
        td_hessian.kernel(subset, min_gap=expected['separation']*1.1, root_tol=1.e-6)


def test_reference_boundary_and_allocation_guard(monkeypatch):
    make, _ = reference('hf-s1-vac')
    td = make(tda=False)
    tda = make()
    for derivative in (td_hessian.gradient, td_hessian.kernel, td_response.polarizability):
        with pytest.raises(NotImplementedError, match='full TD root'):
            derivative(tda)
    for derivative in (tda_hessian.gradient, tda_hessian.kernel, tda_response.polarizability):
        with pytest.raises(NotImplementedError, match='Tamm-Dancoff'):
            derivative(td)
    with pytest.raises(ValueError, match='min_gap'):
        td_hessian.kernel(td, min_gap=0.)
    with pytest.raises(ValueError, match='symmetric'):
        td_response.operators(td, np.tri(td.mol.nao)[None])
    with pytest.raises(ValueError, match='one-based'):
        td_response.polarizability(td, 0)

    def forbidden(*args, **kwargs):
        pytest.fail('allocated response before workspace check')

    monkeypatch.setattr(_td_resolvent, 'matrices', forbidden)
    with pytest.raises(MemoryError, match='workspace'):
        td_response.vibrational(td, max_memory=.001)


def test_fixed_fields_and_origin():
    make, state = reference('hf-t1-opt')
    td = make(tda=False)
    fields = multipole._operators(td.mol, ORIGIN)
    ops = np.concatenate((fields[:3], td._scf.get_ovlp()[None]))
    saved = ops.copy()
    out = td_response.operators(td, ops, state)
    np.testing.assert_array_equal(ops, saved)
    assert abs(out['gradient'][3]-td.mol.nelectron) < 1.e-10
    assert np.max(abs(out['hessian'][3])) < 1.e-10
    for key in ('gradient', 'hessian'):
        np.testing.assert_allclose(out[key], out['ground_'+key]+out['excitation_'+key], atol=1.e-11)
    alpha = td_response.polarizability(td, state, origin=ORIGIN+.5)
    np.testing.assert_allclose(alpha, -out['hessian'][:3, :3], atol=1.e-10, rtol=0.)
    ir = td_response.vibrational(td, state, origin=ORIGIN)
    np.testing.assert_allclose(ir['dipole_dipole'], alpha, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(ir['gradient'], td_hessian.gradient(td, state), atol=1.e-10)
    np.testing.assert_allclose(ir['hessian'], td_hessian.kernel(td, state), atol=1.e-10)
    np.testing.assert_allclose(ir['hessian'].sum(axis=0), 0., atol=1.e-9)
    np.testing.assert_allclose(ir['dipole_derivative'].sum(axis=0), 0., atol=1.e-9)


@pytest.mark.parametrize('method', ['pbe', 'pbe0'])
def test_native_iterative_driver(method):
    if not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    make, s = reference(method+'-s1-vac')
    dense = make(tda=False)
    # A native pure KS calculation uses a squared-frequency action.
    options = dict(make.keywords, tda=False, iterative=True, nstates=2)
    native = solve(*make.args, **options)
    expected = td_hessian.kernel(dense, s)
    value = td_hessian.kernel(native, s, root_tol=1.e-6)
    np.testing.assert_allclose(value, expected, rtol=0., atol=1.e-9)


def test_orca_signed_derivatives_and_numfreq():
    archive = orca.archive()
    assert archive.keys() == dict(orca.inputs()).keys() and len(archive) == 102
    for case in orca.CASES:
        row = orca.report(archive, case, compare=True)
        assert row['overlap'] > .999 and row['gap'] > 1.e-4
        assert row['energy_error'] < 5.e-10 and row['gradient_error'] < 2.e-8
        assert max(row['num_hessian_error'], row['force_error']) < 2.e-7
        assert max(row['force_f_error'], row['moment_r_error'], row['moment_f_error']) < 4.e-6
        assert row['energy_k_error'] < 1.e-5 and row['energy_alpha_error'] < 5.e-4
        assert row['ground_error'] < 2.e-7 and row['num_moment_error'] > .6
        if case.startswith('lih'):
            assert abs(row['frequency']-row['analytic_frequency']) < .005
            assert abs(row['mixed']-row['analytic_moment']) < 2.e-7
            assert abs(row['intensity']-row['analytic_intensity']) > 150.
