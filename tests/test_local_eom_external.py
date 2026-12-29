"""Full-matrix controls of charged residual selection and external energies."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from pyscf.cc.dfuccsd import DFUCCSD
from scipy.linalg import block_diag, null_space

from electrolites import local_eom as rhf, local_ueom as uhf
from electrolites import local_eom_pair as pair, local_ueom_pair as upair
from electrolites import local_eom_ri as ri, local_ueom_ri as uri
from test_local_eom import water
from test_local_eom_pair import solver, _random_space
from test_local_steom_pair import _exact
from test_local_ueom import h5
from test_local_ueom_pair import source, _solver
from test_local_ueom_ri import _frames
from test_steom import fock_space

# Fixtures made available to pytest, including their dependencies.
__all__ = ['water', 'solver', 'h5', 'source', 'fock_space']


def _projected(f, q):
    p = q @ q.T
    c = np.eye(len(q))-p
    return p @ f @ p+c @ f @ c


def _particles(a, b, wedge=False):
    d = np.kron(a, np.eye(len(b)))+np.kron(np.eye(len(a)), b)
    if wedge:
        i, j = np.tril_indices(len(a), -1)
        k = np.arange(len(i))
        u = np.zeros((len(a), len(a), len(i)))
        u[i, j, k] = 1/np.sqrt(2)
        u[j, i, k] = -1/np.sqrt(2)
        u = u.reshape(len(d), -1)
        d = u.T @ d @ u
    return d


def _external_matrix(space, f):
    """Explicit one-body Kronecker sums in the independent spin coordinates."""
    ip, spin = space.sector == 'IP', getattr(space, 'spin', None)
    s = int(spin == 'beta')
    occupied = space.occupied if spin else (space.occupied,)
    n = tuple(map(len, occupied))
    holes = [np.diag(u.T @ x[:len(u), :len(u)] @ u) for u, x in zip(occupied, f)]
    particles = [x[k:, k:] for k, x in zip(n, f)]
    first = n[s] if ip else len(particles[s])
    matrices = [np.zeros((first, first))]
    frames = iter(space.blocks)
    for t in ((s, 1-s) if spin else (0,)):
        if ip:
            for i in range(n[s]):
                for j in range(i if spin and s == t else n[t]):
                    a = _projected(particles[t], next(frames))
                    matrices.append(a-(holes[s][i]+holes[t][j])*np.eye(len(a)))
        else:
            for i in range(n[t]):
                q = next(frames)
                x, y = (q[0], q[-1]) if spin else (q, q)
                a = _particles(_projected(particles[s], x), _projected(particles[t], y),
                               wedge=bool(spin and s == t))
                matrices.append(a-holes[t][i]*np.eye(len(a)))
    return block_diag(*matrices)


def _check(nominal, model, sp, full, f):
    """Use only the explicit full Jacobian and an independent complement basis."""
    j = nominal.matrix(full)
    d = _external_matrix(sp, f)
    assert j.shape == d.shape
    b = full.compress(sp.expand(np.eye(sp.size))).T
    q = null_space(b.T)
    assert_allclose(b.T @ b, np.eye(sp.size), atol=1e-11)
    assert_allclose(b.T @ d @ q, 0., atol=1e-11)
    aa, ab, ba, dd = b.T @ j @ b, b.T @ j @ q, q.T @ j @ b, q.T @ d @ q
    x = model.solve_local(sp, 1, method='dense', estimate=True)
    z = x.external
    e, r, left = x.energies[0], x.right[0], x.left[0]
    assert_allclose(aa @ r, e*r, atol=1e-10)
    assert_allclose(left @ aa, e*left, atol=1e-10)
    a = e*np.eye(len(dd))-dd
    yr, yl = np.linalg.solve(a, ba @ r), np.linalg.solve(a.T, ab.T @ left)
    assert_allclose(z.shift, left @ ab @ yr, atol=1e-11, rtol=0.)
    assert_allclose(z.bound >= np.abs(z.shift)-1e-13, True)
    assert_allclose(z.right_norm, np.linalg.norm(yr)/np.linalg.norm(r), atol=1e-11, rtol=0.)
    assert_allclose(z.left_norm, np.linalg.norm(yl)/np.linalg.norm(left), atol=1e-11, rtol=0.)
    assert_allclose(z.minimum_gap, np.linalg.eigvalsh(dd)[0]-e, atol=1e-11, rtol=0.)
    terms = (q @ yr)*(q @ (ab.T @ left))
    for k in range(len(sp.blocks)):
        sl = slice(full._offset[k], full._offset[k+1])
        assert_allclose(terms[sl].sum(), z.block_shifts[0, k], atol=1e-11, rtol=0.)
    eta = 1e-3
    effective = np.block([[aa, eta*ab], [eta*ba, dd]])
    values = np.linalg.eigvals(effective)
    w = values[np.argmin(abs(values-e))]
    assert_allclose((w-e)/eta**2, z.shift, atol=2e-7, rtol=0.)
    exact = model.solve_local(full, method='dense', estimate=True)
    assert_array_equal(exact.external.shift, 0.)
    assert_array_equal(exact.external.right_norm, 0.)
    assert_array_equal(exact.external.left_norm, 0.)
    assert np.isinf(exact.external.minimum_gap).all()
    with pytest.raises(RuntimeError, match='external gap'):
        model.solve_local(sp, method='dense', estimate=True, min_gap=100.)
    with pytest.raises(ValueError, match='min_gap'):
        model.solve_local(sp, method='dense', estimate=True, min_gap=np.nan)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_rhf_matrix(fock_space, sector):
    c = fock_space[0]
    ref = _exact(c)
    nominal = rhf.Problem(c, sector)
    model = pair.Problem(ref, sector)
    full = ref.full_space(sector)
    a, b = np.array([[.8], [.6]]), np.array([[-.6], [.8]])
    blocks = (a, b, -b, b[:, :0]) if sector == 'IP' else (a, b)
    sp = replace(full, blocks=blocks)
    _check(nominal, model, sp, full, (ref._fock,))


@pytest.mark.parametrize('spin', ['alpha', 'beta'])
@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_uhf_matrix(h5, spin, sector):
    fit = DFUCCSD(h5._scf)
    fit.with_df._cderi = np.linalg.cholesky(fit.mol.intor('int2e', aosym='s4')).T.copy()
    fit.t1, fit.t2 = h5.t1, h5.t2
    fit.e_hf, fit.e_corr, fit.converged = h5.e_hf, h5.e_corr, True
    nominal = uhf.Problem(h5, sector)
    model = uri.Problem(fit, sector)
    full = uhf.full_space(h5, spin, sector=sector)
    sp = _frames(np.random.default_rng(853), full)
    full = replace(full, occupied=sp.occupied)
    f = tuple(c.T @ a @ c for c, a in zip(h5.mo_coeff, h5._scf.get_fock()))
    _check(nominal, model, sp, full, f)


def _no_lift(*args, **kwargs):
    raise AssertionError('unexpected full space rows')


def _compare(canonical, model, space, monkeypatch):
    options = dict(nroots=2, method='davidson', max_space=60, max_cycle=160)
    expected = canonical.solve_local(space, estimate=True, **options)
    with monkeypatch.context() as m:
        for name in ('expand', 'compress', '_local'):
            m.setattr(type(space), name, _no_lift)
        model.prepare(space)
        model.release_intermediates()
        x = model.solve_local(space, estimate=True, **options)
        assert_allclose(x.energies, expected.energies, atol=1e-8, rtol=0.)
        assert_allclose(x.external.block_shifts, expected.external.block_shifts,
                        atol=1e-8, rtol=0.)
        assert_allclose(x.full_residual, expected.full_residual, atol=1e-8, rtol=0.)
        assert x.action_bytes == model.action_bytes
        common = dict(target=.005, max_steps=2, add=2, **options)
        a = model.refine_local(space, weight='amplitude', coverage=.9, **common)
        b = model.refine_local(space, weight='residual', coverage=.9, **common)
        assert a.steps[0].external is not None and b.steps[0].external is None
        if np.max(x.full_residual) > .005:
            for path in (a, b):
                assert path.steps[1].space.size > space.size
                assert path.steps[1].full_residual.max() < x.full_residual.max()
        assert_allclose(a.steps[0].energies, b.steps[0].energies, atol=1e-8, rtol=0.)
        assert_allclose(a.steps[0].external.shift, x.external.shift, atol=1e-8, rtol=0.)
        assert all(isinstance(w, str) for w in a.warnings)
        for bad in (0., 2., True, np.nan):
            with pytest.raises(ValueError, match='coverage'):
                model.refine_local(space, coverage=bad)
        with pytest.raises(ValueError, match='weight'):
            model.refine_local(space, weight='invalid')


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_rhf_streamed(solver, sector, monkeypatch):
    ref = pair.from_dlpno(solver)
    canonical = ri.Problem(rhf.back_transform(solver), sector)
    for mode in ('direct', 'projected'):
        p = pair.Problem(ref, sector, mode=mode, tile=3)
        _compare(canonical, p, ref.local_space(sector), monkeypatch)
    # Empty domains, partial ranks and independent rotations of reverse pairs.
    a = _random_space(ref, sector)
    p = pair.Problem(ref, sector, mode='projected')
    x = p.solve_local(a, estimate=True, method='dense')
    results = p.refine_local(a, target=1e-7, add=3, max_steps=3,
                             coverage=1., estimate=True)
    base = p.refine_local(a, target=1e-7, add=3, max_steps=3)
    assert_allclose(results.steps[0].external.shift, x.external.shift, atol=1e-8, rtol=0.)
    assert len(base.steps) == len(results.steps)
    for old, new in zip(base.steps, results.steps):
        assert_array_equal(old.space.ranks, new.space.ranks)
        assert_allclose(old.energies, new.energies, atol=1e-8, rtol=0.)


@pytest.fixture(scope='module')
def spin_solver(source):
    return _solver(source, 'qro')


@pytest.mark.parametrize('sector', ['IP', 'EA'])
@pytest.mark.parametrize('spin', ['alpha', 'beta'])
def test_uhf_streamed(spin_solver, sector, spin, monkeypatch):
    ref = upair.from_dlpno(spin_solver, missing='zero')
    full = uhf.back_transform(spin_solver, missing='zero')
    canonical = uri.Problem(full, sector)
    for mode in ('direct', 'projected'):
        p = upair.Problem(ref, sector, mode=mode, tile=3)
        _compare(canonical, p, ref.local_space(spin, sector=sector), monkeypatch)


@pytest.mark.parametrize('spin', ['alpha', 'beta'])
def test_uhf_empty_ea(h5, spin):
    from electrolites._local_eom_pair_selection import Bulk

    full = uhf.full_space(h5, spin, sector='EA')
    sp = replace(full, blocks=tuple(tuple(b[:, :0] for b in frame) for frame in full.blocks))
    u = Bulk(sp, 1, 1.)
    for k, frame in enumerate(sp.blocks):
        y = np.random.default_rng(123+k).normal(size=(2, 2, len(frame[0]), len(frame[-1])))
        if len(frame) == 1:
            y -= y.swapaxes(2, 3).copy()
        u.ea(k, frame, y)
    new = u.finish()
    # An empty exterior square requires two directions and an empty
    # rectangle requires one on each leg before either space can grow.
    assert_array_equal(new.ranks, np.ones(len(new.blocks), dtype=int))
    for frame in new.blocks:
        if len(frame) == 1:
            assert frame[0].shape[1] == 2
        else:
            assert frame[0].shape[1] == frame[1].shape[1] == 1
