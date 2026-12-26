"""QRO and ROHF spin amplitudes, rectangular domains and adjoint strips."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from pyscf import gto, scf
from pyscf.cc.dfuccsd import DFUCCSD

from benchmarks.local_ueom import UNCUT
from electrolites import local_ueom as le, local_ueom_pair as pair, local_ueom_ri as ri
from electrolites._local_eom_space import _rotate
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from test_local_ueom import AUX, NH2, _mf, _reference
from test_local_ueom_ri import _frames


@pytest.fixture(scope='module')
def source():
    return _mf(NH2, '6-31g')


def _solver(mf, reference):
    if reference == 'rohf':
        mf = scf.ROHF(mf.mol).run(conv_tol=1e-12)
        assert mf.converged
    d = CPUUDLPNO(mf, reference=reference, auxbasis=AUX, triples=None, ensure_minimum=True,
                  E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, T_CUT_PAIRS=.004, T_CUT_PNO=1e-4)
    d.kernel()
    return d


@pytest.fixture(scope='module', params=('qro', 'rohf'))
def solver(source, request):
    return _solver(source, request.param)


@pytest.fixture(scope='module', params=('zero', 'mp2'))
def refs(solver, request):
    return (le.back_transform(solver, missing=request.param),
            pair.from_dlpno(solver, missing=request.param, tile=4))


def test_spin_amplitudes(refs):
    bt, ref = refs
    assert ref.cc.t1 is ref.cc.t2 is None
    assert ref.cc._scf._eri is None
    assert_array_equal(ref.strong, bt.strong)
    assert not ref.strong.all() and np.tril(ref.strong, -1).any()
    # The pair path evaluates the rotated determinant with the saved AO
    # spin potentials. The control independently recomputes J and K.
    assert_allclose(ref.e_corrected, bt.e_corrected, atol=1e-12, rtol=0.)
    assert_allclose(ref.e_reference, bt.e_reference, atol=1e-11, rtol=0.)
    for u, t, s in zip(ref.occupied, bt.cc.t1, ref.singles):
        assert_allclose(u.T @ t, s, atol=1e-12, rtol=0.)
    for s, t in ((0, 0), (0, 1), (1, 1)):
        d = _rotate(bt.cc.t2[s+t], ref.occupied[s], ref.occupied[t])
        for i in range(len(d)):
            x = ref.doubles(s, t, i)
            assert_allclose(x, d[i], atol=1e-12, rtol=0.)
            if s == t:
                assert_allclose(x, -x.swapaxes(1, 2), atol=1e-12, rtol=0.)
        for j in range(d.shape[1]):
            assert_allclose(ref.doubles(t, s, j), d[:, j].swapaxes(1, 2), atol=1e-12, rtol=0.)
    assert ref.amplitude_bytes < sum(d.nbytes for d in bt.cc.t2)
    assert ref.frame_bytes > 0


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_spin_projected_actions(refs, sector):
    bt, ref = refs
    full = le.Problem(bt, sector)
    projected = ri.Problem(bt, sector)
    p = pair.Problem(ref, sector, tile=4)
    cache = pair.Problem(ref, sector, mode='projected', tile=7)
    rng = np.random.default_rng(1479)
    for spin in ('alpha', 'beta'):
        a = ref.local_space(spin, sector=sector)
        b = ref.full_space(spin, sector=sector)
        assert a.size < b.size == a.sector_size
        assert_array_equal(a.ranks, bt.local_space(spin, sector=sector).ranks)
        c = replace(_frames(rng, b), occupied=b.occupied)
        assert not c.ranks.min()
        for space in (a, b, c):
            x = rng.normal(size=(3, space.size))
            z = space.expand(x)
            diagonal = projected.diagonal(space)
            for op in (p, cache):
                assert_allclose(op.diagonal(space), diagonal, rtol=0., atol=1e-12)
                op.release_intermediates()
            if space is c:
                matrix = full.matrix(space)
                assert_allclose(diagonal, matrix.diagonal(), rtol=0., atol=1e-12)
            for left in (False, True):
                y = full.action(space, x, left=left)
                assert_allclose(p.action(space, x, left=left), y, rtol=0., atol=2e-12)
                assert_allclose(cache.action(space, x, left=left), y, rtol=0., atol=2e-12)
                assert_allclose(p._image(space, z, left), full._image(space, z, left),
                                rtol=0., atol=2e-12)
            assert cache._h is None
            assert p.action_bytes == 8*space.size


def test_no_global_doubles_or_trial_vectors(source, monkeypatch):
    from electrolites import _local_ueom_pno, _local_ueom_ri_action, _local_ueom_ri_factors
    obj = _solver(source, 'qro')
    control = le.back_transform(obj)
    target = {}
    for sector in ('IP', 'EA'):
        p = le.Problem(control, sector)
        for spin in ('alpha', 'beta'):
            space = control.local_space(spin, sector=sector)
            target[sector, spin] = p.solve(space, 1, method='dense')

    def forbidden(*args, **kw):
        raise AssertionError('unexpected unrestricted amplitude or Jacobian assembly')

    for owner, names in [(le, ['back_transform']), (type(control.cc), ['ao2mo', 'init_amps']),
                         (_local_ueom_pno, ['back_transform', '_ov_eris', '_rotate']),
                         (_local_ueom_ri_action, ['project']),
                         (_local_ueom_ri_factors, ['project', '_oovv', '_rotate']),
                         (le.SpinSpace, ['compress', 'expand']),
                         (le.AttachmentSpace, ['compress', 'expand']), (le.Problem, ['matrix'])]:
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    ref = pair.from_dlpno(obj)
    for (sector, spin), y in target.items():
        p = pair.Problem(ref, sector)
        space = ref.local_space(spin, sector=sector)
        roots = p.solve_local(space, 1, method='davidson', check_full=True)
        assert roots.projected_residual.max() < 1e-8
        assert_allclose(roots.energies, y.energies, atol=1e-8, rtol=0.)
        assert_allclose(roots.full_residual, y.full_residual, atol=1e-8, rtol=0.)
        assert_allclose(roots.left @ roots.right.T, np.eye(1), atol=1e-10, rtol=0.)
    assert ref.cc.t2 is None


def test_qro_unscreened(source):
    solver = _reference(source, **UNCUT)
    ref = pair.from_dlpno(solver)
    c = DFUCCSD(ref.cc._scf, frozen=1)
    c.with_df.auxbasis = AUX
    c.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
    assert c.converged
    assert_allclose(ref.e_reference, c.e_tot, atol=1e-8, rtol=0.)
    for sector in ('IP', 'EA'):
        full = le.Problem(c, sector)
        p = pair.Problem(ref, sector, mode='projected')
        for spin in ('alpha', 'beta'):
            space = ref.local_space(spin, sector=sector)
            assert space.size == space.sector_size
            roots = p.solve_local(space, 2, method='davidson', check_full=True)
            answer = full.solve(le.full_space(c, spin, sector=sector), 2, method='dense')
            assert roots.full_residual.max() < 1e-8
            assert_allclose(roots.total_energies, answer.total_energies, atol=1e-7, rtol=0.)


def test_refine_from_empty_spin_spaces(source):
    solver = _solver(source, 'qro')
    ref = pair.from_dlpno(solver, missing='zero')
    bt = le.back_transform(solver, missing='zero')
    for sector, spin in (('IP', 'alpha'), ('EA', 'beta')):
        full = ref.full_space(spin, sector=sector)
        if sector == 'IP':
            frames = tuple(q[:, :0] for q in full.blocks)
        else:
            frames = tuple(tuple(q[:, :0] for q in block) for block in full.blocks)
        empty = replace(full, blocks=frames)
        p = pair.Problem(ref, sector, mode='projected')
        path = p.refine_local(empty, 2, add=4, target=1e-7, max_steps=5)
        assert path.converged and len(path.steps) > 1
        check = pair.Problem(ref, sector).solve_local(empty, 2, check_full=True)
        assert_allclose(check.full_residual, path.steps[0].full_residual, atol=1e-11, rtol=0.)
        control = ri.Problem(bt, sector)
        for roots in path.steps:
            target = control.solve_local(roots.space, 2, check_full=True)
            assert_allclose(roots.energies, target.energies, atol=1e-8, rtol=0.)
            assert_allclose(roots.full_residual, target.full_residual, atol=1e-8, rtol=0.)


def test_validation(source):
    d = _solver(source, 'qro')
    ref = pair.from_dlpno(d)
    with pytest.raises(TypeError, match='from_dlpno'):
        pair.Problem(d, 'EA')
    with pytest.raises(ValueError, match='missing'):
        pair.from_dlpno(d, missing='other')
    with pytest.raises(ValueError, match='spin'):
        ref.doubles(2, 0, 0)
    with pytest.raises(IndexError):
        ref.doubles(0, 1, len(ref.occupied[0]))
    p = pair.Problem(ref, 'EA')
    space = ref.local_space('alpha', sector='EA')
    with pytest.raises(ValueError, match='occupied frame'):
        p.prepare(replace(space, occupied=tuple(-x for x in space.occupied)))
    with pytest.raises(ValueError, match='Lambda'):
        p.solve(space, dyson='fixed_t')


@pytest.mark.parametrize('uncut', (False, True))
def test_two_somos(uncut):
    """Triplet CH2 has two SOMOs and a 4/2 active-occupied partition."""
    atom = 'C 0 0 0; H .03 .89 .74; H 0 -.91 .69'
    mf = scf.UHF(gto.M(atom=atom, basis='6-31g', spin=2, verbose=0)).run(conv_tol=1e-13)
    assert mf.converged
    cuts = UNCUT if uncut else dict(T_CUT_PAIRS=.004, T_CUT_PNO=1e-4)
    solver = _reference(mf, ensure_minimum=True, **cuts)
    ref = pair.from_dlpno(solver)
    assert tuple(map(len, ref.occupied)) == (4, 2)
    if uncut:
        control = DFUCCSD(ref.cc._scf, frozen=1)
        control.with_df.auxbasis = AUX
        control.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
        assert control.converged
        assert_allclose(ref.e_reference, control.e_tot, rtol=0., atol=1e-8)
    else:
        control = le.back_transform(solver)
        assert_allclose(ref.e_reference, control.e_reference, rtol=0., atol=1e-11)
    rng = np.random.default_rng(392)
    for sector in ('IP', 'EA'):
        full = le.Problem(control, sector)
        direct = pair.Problem(ref, sector)
        cache = pair.Problem(ref, sector, mode='projected')
        for spin in ('alpha', 'beta'):
            space = ref.local_space(spin, sector=sector)
            if uncut:
                assert space.size == space.sector_size
            x = rng.normal(size=(2, space.size))
            answer = cache.solve_local(space, 2, method='davidson', check_full=True)
            for left in (False, True):
                y = full.action(space, x, left=left)
                assert_allclose(direct.action(space, x, left=left), y,
                                atol=1e-8 if uncut else 1e-11, rtol=0.)
                vectors = answer.left if left else answer.right
                error = full.action(space, vectors, left=left)-answer.energies[:, None]*vectors
                assert max(np.linalg.norm(error, axis=1)) < 1e-8
