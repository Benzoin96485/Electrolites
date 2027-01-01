"""Lanczos recurrence, independent rank and transition checks, native dispatch."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks import adc_ee as controls
from benchmarks import adc_lanczos_orca as orca
from benchmarks import radc_grad, radc_triplet, uadc_grad
from electrolites import _adc_lanczos, _adc_symmetric, adc_ee


def run(diag, nroots, *, apply=None, guess=None, **kwargs):
    adc = SimpleNamespace(max_memory=1.e5, tol_residual=1.e-10)
    e, q, conv, r = _adc_lanczos.solve(
        adc, apply or (lambda v: diag*v), diag, nroots, guess, adc_ee.Lanczos(**kwargs), np)
    assert conv.all() and np.max(r) < adc.tol_residual
    assert_allclose(q @ q.T, np.eye(nroots), atol=1.e-10, rtol=0.)
    return e, q, adc.lanczos_info


def test_hidden_state_restarts_and_memory(monkeypatch):
    # An invariant sector invisible to any low diagonal unit start contains
    # the true ground state (6 - 5.9). The repeated low states are separate.
    n, width, roots, cap = 600, 4, 4, 20
    d = np.r_[.9, 1., 1., np.linspace(2., 5., n-5), 6., 6.]
    count = 0

    def action(v):
        nonlocal count
        count += 1
        out = d*v
        out[-2:] += 5.9*v[-2:][::-1]
        return out

    eig, sizes = np.linalg.eigh, []

    def reduced(a):
        sizes.append(len(a))
        return eig(a)

    monkeypatch.setattr(np.linalg, 'eigh', reduced)
    budget = (_adc_lanczos._workspace(n, cap, width, roots)+1)/1.e6
    e, q, info = run(d, roots, apply=action, block_size=width, max_space=90, max_memory=budget)
    assert_allclose(e, [.1, .9, 1., 1.], atol=1.e-11, rtol=0.)
    assert_allclose(abs(q[0, -2:]), 1./np.sqrt(2.), atol=1.e-10, rtol=0.)
    assert_allclose(q[2:, 1:3].T @ q[2:, 1:3], np.eye(2), atol=1.e-10, rtol=0.)
    assert info['restarts'] > 1 and info['retained'] == roots+width
    assert info['max_space'] == max(sizes) == info['peak_space'] == cap
    assert info['storage_mb'] == 16*cap*n/1.e6
    assert info['workspace_mb'] <= budget and len(sizes) == info['steps']
    assert info['matvecs'] == count == width*len(sizes)+roots
    with pytest.raises(MemoryError, match='Lanczos workspace'):
        run(d, roots, apply=action, max_memory=.001)
    assert count == info['matvecs']


def test_rank_loss_and_guess_completion():
    # The first guess is already exact. Its image cannot extend the basis.
    d = np.r_[.2, .7, .9, np.full(25, 3.), np.full(30, 4.)]
    guess = np.eye(1, len(d))
    e, _, info = run(d, 3, block_size=3, guess=guess)
    assert info['deflated'] >= 1
    assert_allclose(e, d[:3], atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='dependent'):
        run(d, 3, guess=np.repeat(guess, 2, axis=0))
    with pytest.raises(ValueError, match='accommodate'):
        run(d, 2, guess=np.eye(3, len(d)))


@pytest.mark.parametrize('n,width,roots', [(1, 1, 1), (13, 3, 13), (22, 3, 8), (45, 1, 2)])
def test_nondivisible_and_narrow_blocks(n, width, roots):
    rng = np.random.RandomState(941)
    a = rng.normal(size=(n, n))
    a = a+a.T
    e, _, _ = run(a.diagonal(), roots, apply=a.__matmul__, block_size=width)
    assert_allclose(e, np.linalg.eigvalsh(a)[:roots], atol=1.e-11, rtol=0.)


def test_convergence_and_validation_errors():
    d = np.linspace(.1, 1., 80)
    with pytest.raises(RuntimeError, match='did not converge in 1 steps'):
        run(d, 3, max_cycle=1)
    with pytest.raises(ValueError, match='max_space'):
        run(d, 3, max_space=5)
    with pytest.raises(ValueError, match='finite'):
        run(d*np.nan, 3)
    with pytest.raises(ArithmeticError, match='nonsymmetric'):
        run(d, 3, apply=lambda v: np.roll(v, 1))

    calls = 0

    def corrupted(v):
        nonlocal calls
        calls += 1
        return v if calls <= 3 else -v

    with pytest.raises(ArithmeticError, match='direct validation'):
        run(np.ones(20), 3, apply=corrupted)


@pytest.mark.parametrize('kw', [dict(block_size=0), dict(max_space=1.5), dict(max_space=-2),
                                dict(max_cycle=None), dict(max_cycle=False), dict(max_memory=0),
                                dict(max_memory=True), dict(max_memory=np.nan),
                                dict(max_memory=np.inf)])
def test_bad_limits(kw):
    with pytest.raises(ValueError):
        adc_ee.Lanczos(**kw)


@pytest.fixture(scope='module')
def water():
    return radc_triplet.reference()


@pytest.mark.parametrize('bad', ['davidson', 'other', 1, False, None, {}])
def test_invalid_solver(water, bad):
    with pytest.raises(ValueError, match='solver'):
        adc_ee.solve(water, solver=bad)


@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_determinant_moments(monkeypatch, mode, fit):
    def forbidden(*args, **kwargs):
        raise AssertionError('Lanczos requested a dense or Davidson helper')

    monkeypatch.setattr(_adc_symmetric, 'dense_block', forbidden)
    monkeypatch.setattr(_adc_symmetric, '_seeds', forbidden)
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 1), ())
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
    row = controls.check(mf, 4, frozen, fit=fit, triplet=mode == 'triplet', solver='lanczos')
    assert row['energy'] < 1.e-10 and row['transition'] < 1.e-8


@pytest.mark.parametrize('triplet', [True, False])
@pytest.mark.parametrize('both', [True, False])
def test_core_moments(water, triplet, both):
    flags = dict(core_orbitals=(1, 3), frozen=(0, 6), correlate_core=not both,
                 include_double_core=both, triplet=triplet, auxbasis='cc-pvdz-ri')
    ref = adc_ee.solve(water, 2, **flags)
    result = adc_ee.solve(water, 2, solver='lanczos', **flags)
    assert not hasattr(ref, 'lanczos_history') and result.rank_check['complete']
    sign = np.sign((result.U*ref.U).sum(axis=0))
    assert_allclose(result.E, ref.E, atol=1.e-10, rtol=0.)
    assert_allclose(result.U*sign, ref.U, atol=1.e-8, rtol=0.)
    assert_allclose(result.P, ref.P, atol=1.e-9, rtol=0.)
    assert_allclose(np.asarray(result.X)*sign[:, None, None], ref.X, atol=1.e-8, rtol=0.)


def test_cut_pi_pair():
    mf = radc_triplet.reference('lih')
    ctl = adc_ee.Lanczos(max_space=34)
    result = adc_ee.solve(mf, 2, solver=ctl)
    assert result.window_sizes == (2, 3) and len(result.E) == 3
    assert [a['roots'] for a in result.lanczos_history] == [4, 5]
    assert all(a['restarts'] and a['backend'] == 'cpu' for a in result.lanczos_history)
    assert_array_equal(result.rank_check['observed'][-1], [1, 3])
    assert_allclose(result.E[1], result.E[2], atol=1.e-12, rtol=0.)
    with pytest.raises(RuntimeError, match='spectral ranks'):
        adc_ee.solve(mf, 2, solver=ctl, max_roots=2)


def test_missed_interior_root(monkeypatch, water):
    ref = adc_ee.solve(water, 4)
    solve = _adc_lanczos.solve

    def missing(adc, sigma, diag, nroots, *opts):
        # Exact residuals on the wrong window, including two guard roots.
        if nroots != 5:
            return solve(adc, sigma, diag, nroots, *opts)
        vals = solve(adc, sigma, diag, nroots+1, *opts)
        return tuple(x[[0, 2, 3, 4, 5]] for x in vals)

    monkeypatch.setattr(_adc_lanczos, 'solve', missing)
    raw = adc_ee.solve(water, 3, solver='lanczos', verify_count=False)
    assert raw.rank_check is None and max(raw.residual) < 1.e-9
    assert_allclose(raw.E, ref.E[[0, 2, 3]], atol=1.e-10, rtol=0.)
    result = adc_ee.solve(water, 3, solver='lanczos')
    assert result.window_sizes == (3, 4) and len(result.lanczos_history) == 2
    assert_allclose(result.E, ref.E[:3], atol=1.e-10, rtol=0.)
    assert_allclose(result.P, ref.P[:3], atol=1.e-9, rtol=0.)


def test_orca_solver_and_iteration_controls():
    rows = orca.archive()
    assert orca.audit(rows) == dict(count=15, normal=13, zero_exit_abort=2)
    for name in orca.SYSTEMS:
        default, dav, lan, dav3, lan3 = [rows[name+'/'+k] for k in orca.MODES]
        assert default['solver'] == dav['solver'] == dav3['solver'] == 'Davidson'
        assert lan['solver'] == lan3['solver'] == 'Lanczos'
        assert default['steps'] == dav['steps'] < lan['steps']
        assert dav['cis_guess'] == lan['cis_guess'] >= lan3['cis_guess'] == dav3['cis_guess']
        assert_allclose(default['ev'], dav['ev'], atol=1.e-9, rtol=0.)
        assert_allclose(dav['ev'], lan['ev'], atol=2.e-6, rtol=0.)
        assert lan3['normal'] == (name == 'lih')
    assert rows['methanal/lanczos']['steps'] == rows['methanal/lan3']['steps'] == 150


@pytest.mark.parametrize('key,field,value', [
    ('water/lanczos', 'solver', 'Davidson'), ('water/default', 'ndav', 20),
    ('water/lan3', 'right', [1., 2., 3.]), ('lih/lan3', 'steps', -1),
    ('lih/default', 'last_residual', np.nan), ('methanal/lanczos', 'left_right', [1.]),
    ('water/davidson', 'dipole_left', [[1., 2., 3.]]*3), ('lih/lan3', 'left_right', [0.]*3)])
def test_archive_rejects_corruption(key, field, value):
    rows = orca.archive()
    rows[key][field] = value
    with pytest.raises(ValueError):
        orca.audit(rows)
