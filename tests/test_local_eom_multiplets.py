"""Second-order root interactions and tied selections on all pair sectors."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf.cc import dfuccsd, eom_rccsd
import pytest
from scipy.linalg import null_space

from electrolites import local_ee_pair as ee, local_eom as le, local_eom_pair as pair
from electrolites import local_ueom as ule, local_ueom_ri as uri
from electrolites._local_ee_davidson import lowest
from electrolites._local_ee_pair_refine import Bulk as NeutralBulk
from electrolites._local_eom_multiplets import checked_pair, window_probe, window_separation
from electrolites._local_eom_pair_selection import Bulk
from electrolites._local_ueom_space import AttachmentSpace
from test_local_ee_pair_refine import _fock_matrix
from test_local_eom_external import _external_matrix
from test_local_steom_pair import _exact
from test_local_ueom import h5
from test_local_ueom_ri import _frames
from test_steom import fock_space

__all__ = ['fock_space', 'h5']


def _matrix(roots, j, d, full):
    """Form a full Jacobian and project onto an independent null space."""
    sp = roots.space
    a = full.compress(sp.expand(np.eye(sp.size))).T
    b = null_space(a.T)
    h = b.T @ d @ b
    c = roots.left @ a.T @ j @ b
    g = roots.right @ a.T @ j.T @ b
    values = np.diag(roots.energies)
    for k, e in enumerate(roots.energies):
        u = np.linalg.solve(e*np.eye(len(h))-h, g[k])
        values[:, k] += c @ u
    assert_allclose(roots.external.effective, values, atol=1e-11, rtol=0.)
    assert_allclose(roots.external.spectrum, np.sort_complex(np.linalg.eigvals(values)),
                    atol=1e-11, rtol=0.)
    assert_allclose(values.diagonal(), roots.energies+roots.external.shift, atol=1e-11, rtol=0.)
    return values


def _lmo_crossing(x):
    rng = np.random.default_rng(821)

    def rotate(n):
        return np.linalg.qr(rng.normal(size=(n, n)))[0]

    sp = x.space
    if isinstance(sp, le.LocalSpace):
        u = rotate(sp.nocc)
        target = replace(sp, occupied=u, blocks=tuple(-q for q in sp.blocks))
    else:
        target = _frames(rng, sp)
    y = replace(x, space=target, left=rng.normal(size=x.left.shape),
                right=rng.normal(size=x.right.shape))
    for left in (True, False):
        field = 'left' if left else 'right'
        a, b = [np.linalg.qr(r.space.expand(getattr(r, field)).T)[0] for r in (x, y)]
        expected = np.linalg.svd(a.T @ b, compute_uv=False)
        assert_allclose(x.subspace_cosines(y, [0, 1], [1, 0], left=left),
                        expected, atol=1e-12, rtol=0.)
    with pytest.raises(ValueError, match='active MO'):
        x.subspace_cosines(replace(y, active_mo=-y.active_mo), [0, 1])


def _rotations(p, x, j, d, full):
    """Choose a real nonorthogonal basis inside an exactly tied model span."""
    neutral = x.space.sector == 'EE'
    if not neutral:
        _lmo_crossing(x)
    mix = np.array([[1., 2.], [-.6, .35]])
    a = replace(x, energies=np.repeat(x.energies[0], 2))
    b = replace(a, right=mix @ x.right, left=np.linalg.solve(mix.T, x.left))
    assess = p._assess if neutral else p._measure
    first, sp1 = assess(a, True, .01, 2, .79, True, 1e-8)
    second, sp2 = assess(b, True, .01, 2, .79, True, 1e-8)
    h = _matrix(first, j, d, full)
    g = _matrix(second, j, d, full)
    assert_allclose(g, np.linalg.solve(mix.T, h @ mix.T), atol=1e-12, rtol=0.)
    assert_allclose(second.external.spectrum, first.external.spectrum, atol=1e-11, rtol=0.)
    assert any('near-degenerate' in v for v in first.external.warnings)
    for left in (True, False):
        assert_allclose(first.subspace_cosines(second, [0, 1], left=left), 1.,
                        atol=1e-11, rtol=0.)
    assert sp1.size == sp2.size
    u, v = [full.compress(sp.expand(np.eye(sp.size))) for sp in (sp1, sp2)]
    assert_allclose(u.T @ u, v.T @ v, atol=1e-10, rtol=0.)
    refine = p.refine if neutral else p.refine_local
    with pytest.raises(ValueError, match='tie_tol'):
        refine(x.space, 2, target=.1, tie_tol=1.)
    assert x.window_separation is None
    solve = p.solve if neutral else p.solve_local
    with pytest.raises(RuntimeError, match='between roots 2 and 3'):
        solve(x.space, 2, method='dense', window_gap=100.)
    with pytest.raises(RuntimeError, match='between roots 2 and 3'):
        refine(x.space, 2, method='dense', target=.01, window_gap=100.)
    path = refine(x.space, 2, method='dense', target=.01, add=2, max_steps=2,
                  coverage=.8, weight='amplitude', tie_tol=1e-8)
    assert_allclose(path.steps[0].energies, x.energies, atol=1e-12, rtol=0.)
    assert path.steps[0].external.effective.shape == (2, 2)

    # The canonical packing of full excitation vectors is independent
    # of the projected action used by the extra-root probe.
    basis = full.compress(x.space.expand(np.eye(x.space.size)))
    e = np.sort(np.linalg.eigvals(basis @ j @ basis.T).real)
    if e[2]-e[1] > 1e-7:
        with_gap = solve(x.space, 2, method='dense', window_gap=1e-7)
        assert_allclose(with_gap.window_separation, e[2]-e[1], atol=1e-11, rtol=0.)
        assert_allclose(with_gap.energies, x.energies, atol=1e-12, rtol=0.)


@pytest.mark.parametrize('triplet', (False, True))
def test_spin_adapted(fock_space, triplet):
    cc = fock_space[0]
    ref = _exact(cc)
    p = ee.Problem(ref, triplet=triplet)
    a, b = np.array([[.8], [.6]]), np.array([[-.6], [.8]])
    sp = ee.Space(le.LocalSpace('IP', ref.occupied, (a, b, -b, a[:, :0])), triplet)
    full = p.full_space()
    x = p.solve(sp, 2, method='dense', estimate=True)
    eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(cc)
    imds = eom.make_imds()
    basis = full.expand(np.eye(full.size))
    j = full.compress([eom.matvec(v, imds) for v in basis]).T
    d = _fock_matrix(ref, sp, full)
    _matrix(x, j, d, full)
    _rotations(p, x, j, d, full)
    limit = p.solve(full, 2, method='dense', estimate=True)
    assert_array_equal(limit.external.effective, np.diag(limit.energies))
    for left in (False, True):
        field = 'left' if left else 'right'
        # Compare with an explicit determinant Gram matrix in the complete
        # packing. The left input is an algebraic dual.
        g = full.metric(np.eye(full.size))
        rows = []
        for r in (x, limit):
            w = getattr(r, field)
            if left:
                w = r.space.metric(w, inverse=True)
            v = full.project(r.space, w)
            rows.append(np.linalg.solve(np.linalg.cholesky(v @ g @ v.T), v))
        exact = np.linalg.svd(rows[0] @ g @ rows[1].T, compute_uv=False)
        assert_allclose(x.subspace_cosines(limit, [0, 1], left=left), exact,
                        atol=1e-12, rtol=0.)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_rhf_charged(fock_space, sector):
    c = fock_space[0]
    ref = _exact(c)
    p = pair.Problem(ref, sector)
    full = ref.full_space(sector)
    a, b = np.array([[.8], [.6]]), np.array([[-.6], [.8]])
    blocks = (a, b, -b, b[:, :0]) if sector == 'IP' else (a, b)
    sp = replace(full, blocks=blocks)
    x = p.solve_local(sp, 2, method='dense', estimate=True)
    j = le.Problem(c, sector).matrix(full)
    d = _external_matrix(sp, (ref._fock,))
    _matrix(x, j, d, full)
    _rotations(p, x, j, d, full)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
@pytest.mark.parametrize('spin', ('alpha', 'beta'))
def test_uhf_charged(h5, sector, spin):
    fit = dfuccsd.DFUCCSD(h5._scf)
    fit.with_df._cderi = np.linalg.cholesky(h5.mol.intor('int2e', aosym='s4')).T.copy()
    fit.t1, fit.t2 = h5.t1, h5.t2
    fit.e_hf, fit.e_corr, fit.converged = h5.e_hf, h5.e_corr, True
    p = uri.Problem(fit, sector)
    full = ule.full_space(h5, spin, sector=sector)
    sp = _frames(np.random.default_rng(853), full)
    full = replace(full, occupied=sp.occupied)
    x = p.solve_local(sp, 2, method='dense', estimate=True)
    f = tuple(c.T @ a @ c for c, a in zip(h5.mo_coeff, h5._scf.get_fock()))
    j = ule.Problem(h5, sector).matrix(full)
    d = _external_matrix(sp, f)
    _matrix(x, j, d, full)
    _rotations(p, x, j, d, full)


def test_tied_coverage():
    q = np.eye(3)[:, :1]
    sp = le.LocalSpace('IP', np.eye(2), (q, q, q, q))
    residual = np.array([[0., 1., 0.]])
    for tie_tol, extra in ((None, 1), (1e-8, 2)):
        charged = Bulk(sp, 1, .5, tie_tol)
        neutral = NeutralBulk(ee.Space(sp), 1, .5, tie_tol)
        for k in range(2):
            z = (1.-k*1.e-10)*residual
            charged.ip((3*k,), q, [(z, z)])
            diagonal = next(p for p in neutral.space.pairs if p.i == p.j == k)
            w = z[:, :, None]*q.T
            neutral.observe(diagonal, [(w, None)])
        assert charged.finish().size == sp.size+extra
        assert neutral.finish().size == neutral.space.size+2*extra


def test_tied_rectangle():
    """Do not separate the legs of a tied rank-one omitted component."""
    q = np.eye(3)[:, :0]
    sp = AttachmentSpace('alpha', (np.eye(1), np.eye(1)), (3, 3), ((q,), (q, q)))
    z = np.diag([3., 1., .1])[None]
    for tie_tol, shape in ((None, (2, 1)), (1e-8, (2, 2))):
        select = Bulk(sp, 2, .92, tie_tol)
        select.ea(1, (q, q), (z, z))
        frames = select.finish().blocks[1]
        assert tuple(f.shape[1] for f in frames) == shape


@pytest.mark.parametrize('method', ('davidson', 'dense', 'auto'))
def test_root_probe(method):
    levels = np.array([.25, .5, .5, .75])
    args = dict(method=method, nsingles=2, tol=1e-9, max_cycle=50, max_space=4, memory=1024.)

    def probe(nroots, gap):
        return window_probe(lambda rows: rows*levels, levels, nroots, gap, **args)

    for gap in (True, 0., -1., np.inf, np.nan, 1j):
        with pytest.raises(ValueError, match='window_gap'):
            probe(2, gap)
    assert probe(2, None) is None
    assert probe(4, .25) is None
    assert np.isinf(window_separation(levels, None, .25, 1e-9))
    assert_array_equal(probe(3, .2), levels)
    for n, gap in ((2, 1e-8), (3, .25)):
        with pytest.raises(RuntimeError, match='widen'):
            probe(n, gap)
    with pytest.raises(RuntimeError, match='disagrees'):
        window_separation(levels[1:], levels, .1, 1e-9)


@pytest.mark.parametrize('dense', (False, True))
def test_ritz_conjugates(dense):
    # A real nearly degenerate block. LAPACK returns conjugate vectors
    # with identical real parts, so discarding the imaginary rows fails.
    def solve(offdiag):
        h = np.array([[.37, offdiag, 0.], [-offdiag, .37, 0.], [0., 0., 1.]])

        def apply(rows):
            return rows @ h.T

        if dense:
            e, x = ee._dense(apply, 3, 2, 100.)
        else:
            e, x = lowest(apply, h.diagonal(), 2, 1e-10, 8, 100.)
        assert_allclose(e, .37, atol=1e-13, rtol=0.)
        assert_allclose(x @ x.T, np.eye(2), atol=1e-13, rtol=0.)
        assert_allclose(apply(x), e[:, None]*x, atol=1e-12, rtol=0.)

    solve(1e-13)
    with pytest.raises(RuntimeError, match='complex'):
        solve(1e-5)


def test_two_sided_ritz():
    """The root window is resolved but the individual dual labels are inaccurate."""
    from electrolites.ueom_dyson import _pair
    e = np.array([.95, .95+2e-9])
    r = np.array([[1., 1.e-4], [1e-5, 1.]])
    h = np.diag(e)
    x = np.eye(2)
    with pytest.raises(RuntimeError, match='biorthogonal'):
        _pair(e, r, e, x)
    w, y, z, refined = checked_pair(e, r, e, x, lambda a: a @ h.T, 1e-9)
    assert refined
    assert_allclose(w, e, atol=1e-14, rtol=0.)
    assert_allclose(y @ z.T, np.eye(2), atol=1e-12, rtol=0.)
    assert_allclose(y @ h.T, w[:, None]*y, atol=1e-13, rtol=0.)
    assert_allclose(z @ h, w[:, None]*z, atol=1e-13, rtol=0.)
    with pytest.raises(RuntimeError, match='singular'):
        checked_pair(e, r[[0, 0]], e, x, lambda a: a @ h.T, 1e-9)
    with pytest.raises(RuntimeError, match='energies'):
        checked_pair(e, r, e+.1, x, lambda a: a @ h.T, 1e-9)
    with pytest.raises(RuntimeError, match='disagree'):
        checked_pair(e, r, e, x, lambda a: a @ h.T+1., 1e-9)
    with pytest.raises(RuntimeError, match='complex'):
        checked_pair(e, r, e, x, lambda a: a @ [[1., .01], [-.01, 1.]], 1e-9)


def test_charged_ritz_rechecks(fock_space, monkeypatch):
    ref = _exact(fock_space[0])
    p = pair.Problem(ref, 'IP')
    sp = ref.full_space('IP')
    d = np.arange(sp.size, dtype=float)
    d[:2] = [.95, .95+2e-9]
    monkeypatch.setattr(p, 'diagonal', lambda space: d)
    monkeypatch.setattr(p, 'action', lambda space, rows, **kwargs: rows*d)
    raw = np.eye(2, sp.size)
    raw[0, 1] = 1e-4

    def side(*args):
        return d[:2], raw

    monkeypatch.setattr(le, '_davidson', side)
    options = dict(method='davidson', tol=1e-9)
    with pytest.raises(RuntimeError, match='biorthogonal'):
        p.solve_local(sp, 2, **options)
    y = p.solve_local(sp, 2, window_gap=1e-7, **options)
    assert y.pair_refined
    assert_allclose(y.energies, d[:2], atol=1e-13, rtol=0.)
    assert_allclose(y.right @ y.left.T, np.eye(2), atol=1e-13, rtol=0.)
    assert y.projected_residual.max() < 1e-12
    # A component outside the two-root span is too large and must fail
    # the full projected test even though two-sided eigenvalues agree.
    raw[1, 2] = 1e-5
    with pytest.raises(RuntimeError, match='projected EOM residual'):
        p.solve_local(sp, 2, window_gap=1e-7, **options)
