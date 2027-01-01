"""Locked physical-space solves, rank recovery and native batch validation."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks import adc_ee as determinant
from benchmarks import adc_rootwise_orca as orca
from benchmarks import radc_grad, radc_triplet, uadc_grad
from electrolites import _adc_lanczos as block
from electrolites import _adc_rootwise as rw
from electrolites import _adc_symmetric as symmetric
from electrolites import adc_ee

METHODS = ['davidson', 'lanczos']


def run(d, roots, method='davidson', *, action=None, **kwargs):
    a = SimpleNamespace(tol_residual=1.e-9, max_memory=1.e5)
    cfg = adc_ee.Rootwise(method=method, **kwargs)
    e, v, conv, r = rw.solve(a, action or (lambda x: d*x), d, roots, None, cfg, np)
    h = a.rootwise_info
    assert conv.all() and max(r) == h['max_residual'] < a.tol_residual
    assert len(h['locks']) == roots
    assert all(q['projected_residual'] < h['local_tol'] for q in h['locks'])
    assert_allclose(v @ v.T, np.eye(roots), atol=1.e-11, rtol=0.)
    return e, v, h


@pytest.mark.parametrize('method', METHODS)
def test_hidden_low_sector_and_memory(method, monkeypatch):
    # Lowest exact eigenvalue .1 in a high-diagonal disconnected pair.
    n, k, m = 600, 5, 16
    d = np.r_[.9, 1., 1., 1.4, np.linspace(2., 5., n-6), 6., 6.]
    counter = 0

    def action(x):
        nonlocal counter
        counter += 1
        y = x*d
        y[-2:] += 5.9*x[-2:][::-1]
        return y

    sizes = []
    eigh = np.linalg.eigh

    def monitor(a):
        sizes.append(len(a))
        return eigh(a)

    monkeypatch.setattr(np.linalg, 'eigh', monitor)
    extra = 8*(2*k*n+12*k**2)
    budget = (block._workspace(n, m, 2, 1)+extra+1)/1.e6
    e, v, h = run(d, k, method, action=action, max_space=80, max_memory=budget)
    assert_allclose(e, [.1, .9, 1., 1., 1.4], atol=1.e-10, rtol=0.)
    assert_allclose(abs(v[0, -2:]), 1./np.sqrt(2.), atol=1.e-9, rtol=0.)
    assert_allclose(v[2:4, 1:3].T @ v[2:4, 1:3], np.eye(2), atol=1.e-10, rtol=0.)
    assert h['matvecs'] == counter == sum(q['matvecs'] for q in h['locks'])+2*k
    assert h['storage_mb'] == 8*(2*m+k)*n/1.e6
    assert h['workspace_mb'] < budget and h['max_space'] == m
    assert max(sizes) == h['peak_space'] == m and h['restarts'] > 1
    with pytest.raises(MemoryError, match='rootwise workspace'):
        run(d, k, method, action=action, max_memory=.01)
    assert counter == h['matvecs']


@pytest.mark.parametrize('method', METHODS)
def test_energy_dependent_elimination(method):
    # The full-space lock has a doubles component. Orthogonality of just
    # singles would be incorrect even in this two-singles model.
    a = np.array([[.4, .09], [.09, .64]])
    d = np.array([1., 1.5, 2., 2.2])
    c = np.array([[.2, -.22], [.16, -.09], [.03, .07], [.12, -.03]])
    full = np.block([[a, c.T], [c, np.diag(d)]])
    e, v, _ = run(full.diagonal(), 2, method, action=full.__matmul__)
    assert_allclose(e, np.linalg.eigvalsh(full)[:2], atol=1.e-12, rtol=0.)
    assert abs(v[0, :2] @ v[1, :2]) > .01
    for value, x in zip(e, v):
        z = (c @ x[:2])/(value-d)
        assert_allclose(x[2:], z, atol=1.e-10, rtol=0.)
        assert_allclose(a @ x[:2]+c.T @ z, value*x[:2], atol=1.e-10, rtol=0.)
    wrong = c.T @ ((c @ v[1, :2])/(e[0]-d))
    assert np.linalg.norm(wrong-c.T @ v[1, 2:]) > .01


@pytest.mark.parametrize('method', METHODS)
def test_locked_rotation_and_original_residual(method):
    rng = np.random.RandomState(702)
    n = 29
    basis = np.linalg.qr(rng.normal(size=(n, n)))[0]
    a = (basis*np.r_[.3, .3, .4, np.linspace(.9, 3., n-3)]) @ basis.T
    locked = basis[:, :2].T
    angle = .53
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    opts = rw.Rootwise(method=method, max_space=16)
    storage = np.empty((2+opts.max_space, n))
    images = np.empty((opts.max_space, n))
    y = rng.normal(size=n)
    for q in (locked, rot @ locked):
        assert_allclose(rw._project(y, q), rw._project(y, locked), atol=1.e-14)
        storage[:2] = q
        rw._search(a.__matmul__, a.diagonal(), a.diagonal().argsort(), storage, images, 2,
                   opts, 1.e-10, np.random.RandomState(44), np)
        assert abs(abs(storage[2] @ basis[:, 2])-1.) < 1.e-10
        e, rows, *_ = rw._refine(a.__matmul__, storage[:3], 1.e-9, np)
        assert_allclose(e, [.3, .3, .4], atol=1.e-11, rtol=0.)
        assert_allclose(np.linalg.norm(rows[:2] @ y), np.linalg.norm(locked @ y), atol=1.e-10)
    # Every restricted Rayleigh-Ritz vector has zero projected residual.
    # A contaminated lock still fails its original unprojected equation.
    wrong = locked.copy()
    wrong[0] = c*locked[0]+s*basis[:, 4]
    with pytest.raises(ArithmeticError, match='original-space'):
        rw._refine(a.__matmul__, wrong, 1.e-9, np)
    with pytest.raises(ArithmeticError, match='nonorthogonal'):
        rw._refine(a.__matmul__, np.repeat(locked[:1], 2, axis=0), 1.e-9, np)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('dim,roots', [(1, 1), (2, 2), (7, 7), (8, 6), (14, 13)])
def test_complete_or_small_window(dim, roots, method):
    d = np.repeat(np.arange(1., dim+1), 3)[:dim]
    e, _, _ = run(d, roots, method)
    assert_allclose(e, d[:roots], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('kwargs', [dict(max_space=None), dict(max_cycle=False), dict(max_memory=0),
                                    dict(method='x'), dict(method=1), dict(max_space=-2),
                                    dict(max_memory=np.inf), dict(max_cycle=3.5)])
def test_bad_controls(kwargs):
    with pytest.raises(ValueError):
        rw.Rootwise(**kwargs)


def test_invalid_projection_or_nonconvergence():
    d = np.linspace(.1, .8, 20)
    with pytest.raises(ValueError, match='finite'):
        run(d*np.nan, 1)
    with pytest.raises(ValueError, match='max_space'):
        run(d, 1, max_space=2)
    with pytest.raises(RuntimeError, match='root 1'):
        run(d, 3, max_cycle=1)
    with pytest.raises(ArithmeticError, match='nonsymmetric'):
        run(d, 2, action=lambda v: np.roll(v, 1))


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('mode', ['singlet', 'triplet', 'radical'])
@pytest.mark.parametrize('fit', [False, True])
def test_independent_determinants(monkeypatch, mode, method, fit):
    def forbidden(*args, **kwargs):
        raise AssertionError('simultaneous eigensolver requested')

    monkeypatch.setattr(symmetric, 'dense_block', forbidden)
    monkeypatch.setattr(symmetric, '_seeds', forbidden)
    monkeypatch.setattr(block, 'solve', forbidden)
    if mode == 'radical':
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        frozen = ((0, 1), ())
    else:
        mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
        frozen = (0, 3)
    row = determinant.check(mf, 4, frozen, fit=fit, triplet=mode == 'triplet',
                            solver=rw.Rootwise(method=method))
    assert row['energy'] < 1.e-10 and row['transition'] < 1.e-8


@pytest.mark.parametrize('triplet', [False, True])
@pytest.mark.parametrize('method', METHODS)
def test_nonprefix_cvs(method, triplet):
    mf = radc_triplet.reference()
    opts = dict(core_orbitals=(1, 3), frozen=(0, 6), triplet=triplet,
                correlate_core=triplet, include_double_core=not triplet, auxbasis='cc-pvdz-ri')
    ref = adc_ee.solve(mf, 2, **opts)
    a = adc_ee.solve(mf, 2, solver=rw.Rootwise(method=method), **opts)
    sign = np.sign((a.U*ref.U).sum(axis=0))
    assert_allclose(a.E, ref.E, atol=1.e-10, rtol=0.)
    assert_allclose(a.U*sign, ref.U, atol=1.e-8, rtol=0.)
    assert_allclose(np.asarray(a.X)*sign[:, None, None], ref.X, atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('method', METHODS)
def test_cut_pi_group(method):
    mf = radc_triplet.reference('lih')
    ctl = rw.Rootwise(method=method, max_space=12)
    a = adc_ee.solve(mf, 2, solver=ctl)
    assert a.window_sizes == (2, 3) and len(a.E) == 3
    assert [q['roots'] for q in a.rootwise_history] == [4, 5]
    assert all(q['restarts'] and q['backend'] == 'cpu' for q in a.rootwise_history)
    assert_array_equal(a.rank_check['observed'][-1], [1, 3])
    # Reconstruct the expanded spatial metric directly by index exchange.
    # The Euclidean product of the public columns is not this metric.
    occ, vir = a._adc_es._nocc, a._adc_es._nvir
    doubles = a.U[occ*vir:].T.reshape(3, occ, occ, vir, vir)
    pair = np.einsum('pijab,qijba->pq', doubles, doubles)
    gram = a.U.T @ a.U
    assert np.max(abs(gram-np.eye(3))) > 1.e-3
    assert_allclose(gram-.5*pair, np.eye(3), atol=1.e-10, rtol=0.)
    ref = adc_ee.solve(mf, 3)
    assert_allclose(a.P[1:].sum(), ref.P[1:].sum(), atol=1.e-9, rtol=0.)
    with pytest.raises(RuntimeError, match='spectral ranks'):
        adc_ee.solve(mf, 2, max_roots=2, solver=ctl)


def test_regrow_missing_interior_root(monkeypatch):
    solve = rw.solve
    mf = radc_triplet.reference()
    ref = adc_ee.solve(mf, 4)

    def skip(adc, sigma, diag, nroots, *opts):
        if nroots == 5:
            result = solve(adc, sigma, diag, nroots+1, *opts)
            return tuple(q[[0, 2, 3, 4, 5]] for q in result)
        return solve(adc, sigma, diag, nroots, *opts)

    monkeypatch.setattr(rw, 'solve', skip)
    raw = adc_ee.solve(mf, 3, solver='rootwise', verify_count=False)
    assert_allclose(raw.E, ref.E[[0, 2, 3]], atol=1.e-10, rtol=0.)
    a = adc_ee.solve(mf, 3, solver='rootwise')
    assert a.window_sizes == (3, 4) and len(a.rootwise_history) == 2
    assert a.rootwise_history[0]['method'] == 'davidson'
    assert_allclose(a.E, ref.E[:3], atol=1.e-10, rtol=0.)
    assert_allclose(a.P, ref.P[:3], atol=1.e-9, rtol=0.)


def test_native_batches_and_missing_states():
    rows = orca.archive()
    assert orca.audit(rows) == dict(count=26, normal=18, batch_complete=17,
                                    prefix_match=13, zero_exit_abort=8, partial=7)
    water = rows['water/each_lan']
    assert [b['status'] for b in water['batches']] == ['ok', 'svd']
    assert water['any_batch_ok'] and not water['converged'] and not water['exit']
    assert orca.matching_ranks(rows, 'methanal/each_dav') == [[1], [3], [4]]
    assert orca.matching_ranks(rows, 'methanal/each_dav_n4') == [[1], [3], [4], [5]]
    for n in (3, 5):
        key = 'methanal/each_dav_off'+str(n)
        row = rows[key]
        assert orca.matching_ranks(rows, key) == [[1]]*n
        assert row['printed_order'].index(1) == row['final_index'] == n//2
        assert np.ptp(row['ev']) < 1.e-7
        assert all(any([i, a] == [7, 8] and abs(abs(value)-.67575) < 1.e-5
                       for i, a, value in group) for group in row['singles'])
        assert orca.matching_ranks(rows, 'methanal/dav_off'+str(n)) == [[i+1] for i in range(n)]


def test_native_premature_success():
    rows = orca.archive()
    assert orca.matching_ranks(rows, 'lih/each_lan') == [[1], [2, 3], [2, 3]]
    key = 'lih/each_dav3'
    row = rows[key]
    assert row['normal'] and not row['converged'] and not row['exit']
    assert [b['status'] for b in row['batches']] == ['ok', 'limit', 'ok']
    assert row['batches'][1]['residual'] > .001
    assert not any(k in row for k in ['ev', 'right', 'left_right'])
    assert np.ptp(row['rejected']['ev'][1:]) > .2387
    with pytest.raises(ValueError, match='incomplete'):
        orca.matching_ranks(rows, key)
    rows['water/each_lan']['batches'].pop()
    with pytest.raises(ValueError, match='missing batch'):
        orca.audit(rows)


@pytest.mark.parametrize('key,field,value', [
    ('lih/each_dav3', 'converged', True), ('lih/each_dav3', 'left', [0., 1., 2.]),
    ('water/each_lan', 'mode', 'together'), ('water/each_lan', 'any_batch_ok', False),
    ('water/each_dav', 'batches', []), ('methanal/dav', 'homing', 'off'),
    ('methanal/each_dav_off3', 'final_index', 0), ('methanal/each_dav_off5', 'nroots', 3)])
def test_archive_rejects_corruption(key, field, value):
    rows = orca.archive()
    rows[key][field] = value
    with pytest.raises(ValueError):
        orca.audit(rows)
