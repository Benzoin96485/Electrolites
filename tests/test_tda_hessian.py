"""Independent gradients, rigid motions and response guards for TDA Hessians."""
from copy import copy

import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import libxc

from benchmarks.tda_hessian import CASES, _match, flat, reference, stationary
from benchmarks.tda_hessian_orca import DATA, inputs, probes
from benchmarks.triplet_grad import solve
from electrolites import _td_response, _tda_grid, tda_hessian, triplet_grad


@pytest.fixture(scope='module')
def water():
    return gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='sto-3g', verbose=0)


def _solve(mol, xc='rhf', singlet=True, tda=True):
    return solve(mol, xc, tda, level=0, dense=True, polish=True, singlet=singlet)


@pytest.fixture(scope='module')
def singlet(water):
    return _solve(water)


@pytest.mark.parametrize('name', ['water-hf-s1', 'water-hf-s2', 'lih-hf-s1', 'h2co-hf-s1'])
def test_independent_orca_numerical_gradient_derivatives(name):
    td = reference(name)
    row = CASES[name]
    r = tda_hessian.analyze(td, row['state'])
    h = flat(r['hessian'])
    ref = row['probe']['variants']['num']['aligned']
    np.testing.assert_allclose(h, ref, atol=1.1e-5, rtol=0.)
    assert abs(r['energy']-row['energy']) < 2.e-7
    assert r['spin'] == 'singlet' and r['backend'] == 'cpu'
    for key in ('asymmetry', 'root_residual', 'orbital_residual', 'cpscf_residual', 'cptda_residual'):
        assert r[key] < 1.e-8
    np.testing.assert_allclose(r['hessian'].sum(axis=0), 0., atol=1e-9)
    for axis in np.eye(3):
        # Away from equilibrium the Hessian acting on an infinitesimal
        # rotation gives the corresponding rotation of the gradient.
        dr = np.cross(axis, td.mol.atom_coords()).ravel()
        np.testing.assert_allclose(h @ dr, np.cross(axis, r['gradient']).ravel(), atol=1e-9)


def test_orca_internal_curvatures():
    rows = [p for p in probes() if p['step'] == .002]
    assert len(rows) == 7
    for p in rows:
        assert abs(p['gradient_fd']-p['energy_fd']) < 6e-5
        assert abs(p['analytic']-p['gradient_fd']) > .009


@pytest.mark.parametrize('xc', ['rhf', 'lda', 'lda,vwn', 'pbe', 'pbe0'])
@pytest.mark.parametrize('spin', [True, False])
def test_reoptimized_derivatives(water, xc, spin):
    if xc not in ('rhf', 'lda') and not libxc.test_deriv_order(xc, 4):
        pytest.skip('Libxc without fourth derivatives')
    td = _solve(water, xc, spin)
    r = tda_hessian.analyze(td, block_size=311)
    direction = np.random.default_rng(174).normal(size=(3, 3))
    direction /= np.linalg.norm(direction)
    h = r['hessian']
    np.testing.assert_allclose(h.sum(axis=0), 0., atol=1.e-8)
    analytical = np.einsum('abij,bj->ai', h, direction)
    estimates = []
    for step in (.001, .0005):
        gradients = []
        for sign in [1, -1]:
            x = water.atom_coords()+sign*step*direction
            other = _solve(water.set_geom_(x, unit='Bohr', inplace=False), xc, spin)
            g = triplet_grad._contract(other, _td_response.solve(other, 1, tol=1.e-12))[0]
            gradients.append(g)
        estimates.append((gradients[0]-gradients[1])/(2*step))
    np.testing.assert_allclose((4*estimates[1]-estimates[0])/3, analytical, atol=1.e-8, rtol=0.)


def test_phase_and_gradient(singlet):
    other = copy(singlet)
    other.xy = [(-x, 0) for x, _ in singlet.xy]
    env = singlet.mol._env.copy()
    r = tda_hessian.analyze(singlet)
    np.testing.assert_allclose(tda_hessian.kernel(other), r['hessian'], atol=1.e-12)
    np.testing.assert_array_equal(singlet.mol._env, env)
    np.testing.assert_allclose(r['gradient'], singlet.Gradients().kernel(state=1), atol=1.e-7)


def test_rigid_rotation(water, singlet):
    q, _ = np.linalg.qr(np.random.default_rng(101).normal(size=(3, 3)))
    moved = water.set_geom_(water.atom_coords() @ q+[1., 2., 3.], unit='Bohr', inplace=False)
    h = tda_hessian.kernel(singlet)
    np.testing.assert_allclose(tda_hessian.kernel(_solve(moved)), q.T @ h @ q, atol=1.e-9, rtol=0.)


def test_vibrations_and_ic():
    result = stationary()
    for row in result['surfaces']:
        assert row['gradient'] < 2.e-8
        assert abs(row['analytic']-row['curvature']) < 4.e-8
        control = DATA['stationary'][f"lih-s{row['state']}-num"]
        assert abs(row['analytic']-control['hessian'][5][5]) < 1.e-7
        assert abs(row['frequency']-control['frequency']) < .02
    assert result['rate'] == pytest.approx(1125863.0715, rel=1.e-6)
    assert result['e00'] == pytest.approx(19411.43014, abs=.0003)


def test_benchmark_reports_a_root_permutation():
    td = reference('water-vwn5-s2')
    xyz = td.mol.atom_coords()
    xyz[0, 2] -= .008
    other = reference('water-vwn5-s2', mol=td.mol.set_geom_(xyz, unit='Bohr', inplace=False))
    with pytest.raises(RuntimeError, match='root order changed'):
        _match(td, other, 2, False)
    k, overlap = _match(td, other, 2, True)
    assert k == 3 and overlap[1] < .003 and overlap[2] > .998
    assert _match(td, other, 1, False)[0] == 1


def test_replay_inputs():
    decks = dict(inputs())
    assert len(decks) == 140
    assert all(value.endswith('*\n') for value in decks.values())
    assert 'Increment 0.001' in decks['num2/water-hf-s1']
    assert 'EnGrad' in decks['probe/water-hf-s1-0']


def test_hidden_degeneracy():
    td = reference('lih-hf-s1')
    # The third root, degenerate with the second, was not supplied.
    td.nstates = 2
    td.e, td.xy, td.converged = td.e[:2], td.xy[:2], td.converged[:2]
    with pytest.raises(ValueError, match='isolated'):
        tda_hessian.kernel(td, 2)


def test_grid_weight_derivatives(water):
    atoms = water.atom_coords()
    coords = np.random.default_rng(70).normal(size=(11, 3))
    a = np.array([[0., .1, .1], [-.1, 0., 0.], [-.1, 0., 0.]])
    value, grad, hess = _tda_grid._partition(atoms, 1, coords, a)
    assert (value >= 0.).all() and (value <= 1.).all()
    np.testing.assert_allclose(grad.reshape(3, 3, -1).sum(axis=0), 0., atol=1e-12)
    for i, direction in enumerate(np.eye(9).reshape(9, 3, 3)):
        vals = []
        for sign in (1, -1):
            delta = sign*direction*.00001
            vals.append(_tda_grid._partition(atoms+delta, 1, coords+delta[1], a)[1])
        np.testing.assert_allclose((vals[0]-vals[1])/.00002, hess[i], atol=2.e-8, rtol=0.)


def test_missing_fourth_derivative(water, monkeypatch):
    td = _solve(water, 'pbe')
    monkeypatch.setattr(libxc, 'test_deriv_order', lambda xc, n, **kw: n < 4)
    with pytest.raises(NotImplementedError, match='fourth'):
        tda_hessian.kernel(td)


def test_bad_reference_and_full_td(water, singlet):
    with pytest.raises(NotImplementedError, match='Tamm-Dancoff'):
        tda_hessian.kernel(_solve(water, tda=False))
    with pytest.raises(NotImplementedError, match='global'):
        tda_hessian.kernel(_solve(water, 'wb97x'))
    with pytest.raises(MemoryError, match='max_memory'):
        tda_hessian.kernel(singlet, max_memory=.01)
    with pytest.raises(ValueError, match='isolated'):
        tda_hessian.kernel(singlet, min_gap=1.)
    td = copy(singlet)
    td.e = td.e+.01
    with pytest.raises(RuntimeError, match='residual'):
        tda_hessian.kernel(td)


@pytest.mark.parametrize('kw', [dict(state=0), dict(state=True), dict(state=18), dict(max_memory=-1),
                                dict(min_gap=-.1), dict(min_gap=np.nan), dict(block_size=True),
                                dict(block_size=1.5), dict(root_tol=False), dict(root_tol=0.)])
def test_bad_arguments(singlet, kw):
    with pytest.raises(ValueError):
        tda_hessian.kernel(singlet, **kw)
