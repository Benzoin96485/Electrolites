"""Matrix-free actions, projected residuals and omitted-root controls."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ndo_davidson as bench
from benchmarks.ndo_cis_grad import ARCHIVE, model
from benchmarks.znddo import ARCHIVE as ZARCHIVE, determinant, model as zmodel
from electrolites import ndo_post
from electrolites._ndo_response import _Action
from electrolites._population import host
from electrolites.ndo import NDO
from electrolites.ndo_davidson import _iterate, DavidsonConvergenceError

DATA = json.loads(ARCHIVE.read_text())
ZDATA = json.loads(ZARCHIVE.read_text())
MODELS = ['cndo-1', 'cndo-2', 'cndo-s', 'indo-1', 'indo-2', 'indo-s', 'zindo-1', 'zindo-2',
          'zindo-s', 'mndo', 'am1', 'pm3', 'znddo-1', 'znddo-2']


def _mf(key, backend='cpu'):
    if key[0].isdigit():
        mf = zmodel(ZDATA, key, backend)
        seed, _ = determinant(mf, ZDATA['results'][key])
        mf.kernel(seed, mom=True)
        return mf
    return model(DATA, key, backend).run()


def _actions(mf, frozen=0, nvir=None):
    """Compare batched AO contractions with the independent SCF and MO paths."""
    blocks = ndo_post._spaces(mf, frozen, nvir)
    rng = np.random.default_rng(3214)
    xp = mf._xp
    densities = xp.asarray(rng.normal(size=(3, len(blocks), mf.nao, mf.nao)))
    ref = xp.stack([mf._veff(d) for d in densities])
    for mult in [None] if mf.unrestricted else [1, 3]:
        for static in (True, False):
            h = ndo_post._response(mf, blocks, mult, static=static)
            op = _Action(mf, blocks, mult, static=static, tile=5, block_size=2)
            if mult != 3 and not static:
                check = op.interaction.apply(densities, mf._fac)
                assert_allclose(host(check), host(ref), rtol=0, atol=2e-13)
            x = xp.asarray(rng.normal(size=(7, len(h))))
            assert_allclose(host(op(x)), host(x @ h), rtol=0, atol=1e-12)
            assert_allclose(host(op.diagonal()), host(h.diagonal()), rtol=0, atol=1e-13)


def _check_cis(mf, roots=4, *, singlet=None, frozen=0, nvir=None, **controls):
    params = dict(singlet=singlet, frozen=frozen, nvir=nvir, dipole='ndo')
    dense = mf.cis(roots, **params)
    assert dense.diagnostics is None
    result = mf.cis(roots, **params, solver='davidson', **controls)
    d = result.diagnostics
    assert_allclose(result.energies, dense.energies, atol=2e-10, rtol=0)
    x = np.hstack([s.reshape(roots, -1) for s in result.amplitudes])
    assert_allclose(x @ x.T, np.eye(roots), atol=1e-12, rtol=0)
    blocks = ndo_post._spaces(mf, frozen, nvir)
    h = host(ndo_post._response(mf, blocks, dense.multiplicity))
    residuals = np.linalg.norm(x @ h-result.energies[:, None]*x, axis=1)
    assert_allclose(residuals, d.residuals, atol=2e-13, rtol=0)
    assert max(np.r_[d.residuals, d.guard_residuals]) <= controls.get('tol', 1e-8)
    assert_allclose(d.guard_energies, np.linalg.eigvalsh(h)[roots:roots+2], atol=2e-10, rtol=0)
    if not d.boundary_degenerate:
        # Complete degenerate clusters have invariant traces.
        assert_allclose(result.oscillator_strengths.sum(), dense.oscillator_strengths.sum(),
                        atol=3e-7, rtol=0)
        assert_allclose(result.spin_square.sum(), dense.spin_square.sum(), atol=3e-7, rtol=0)
    return result


def _check_stability(mf):
    for breaking in [False] if mf.unrestricted else [True, False]:
        dense = mf.stability(spin_breaking=breaking)
        it = mf.stability(spin_breaking=breaking, solver='davidson')
        assert dense.diagnostics is None
        assert dense.stable == it.stable
        assert abs(it.curvature-dense.curvature) < 1e-10
        blocks = ndo_post._spaces(mf, 0, None)
        mult = None if mf.unrestricted else (3 if breaking else 1)
        h = ndo_post._response(mf, blocks, mult, static=True)
        x = np.concatenate([v.ravel() for v in it.rotations])
        assert abs(x @ x-1) < 1e-12
        r = x @ host(h)-it.curvature*x/(2*mf._fac)
        assert abs(np.linalg.norm(r)-it.diagnostics.residuals[0]) < 2e-13


@pytest.mark.parametrize('token', MODELS)
@pytest.mark.parametrize('name', ['wat_s_1', 'watp_u_1'])
def test_valence_models(token, name):
    mf = _mf(token+'_'+name)
    _actions(mf)
    _check_cis(mf)
    if not mf.unrestricted:
        _check_cis(mf, singlet=False)
    _check_stability(mf)


@pytest.mark.parametrize('key', ['pm3_nh2_u_2', 'am1_fo_s_2', 'zindo-s_cu2cl2p_u_1',
                                 'znddo-1_cu2cl2_s_1', '1_fecl2'])
def test_frozen_and_empty_spin(key):
    mf = _mf(key)
    _actions(mf, 1, 2)
    _check_cis(mf, 3, frozen=1, nvir=2, tol=1e-10)
    if mf.unrestricted:
        # No occupied beta orbitals remain. Alpha still has singles.
        frozen = min(mf.nelec)
        _actions(mf, frozen)
        result = _check_cis(mf, 1, frozen=frozen)
        assert result.amplitudes[1].size == 0


@pytest.mark.parametrize('key,n', [('1_fecl2', 122), ('2_fecl2', 40), ('1_mnh', 16),
                                   ('1_ticl4', 16), ('2_ticl4', 16)])
def test_omitted_roots(key, n):
    mf = _mf(key)
    ref = ZDATA['results']
    long = np.asarray(ref[key+'_xn_'+str(n)]['ev'])/27.2113834
    short = np.asarray(ref[key+'_cis']['ev'])/27.2113834
    for seed in (8731, 310):
        r = _check_cis(mf, seed=seed, tol=1e-10)
        assert_allclose(r.energies, long, atol=5e-6, rtol=0)
        assert max(abs(r.energies-short)) > .001
        if key == '1_fecl2':
            assert r.energies[0] < 0 and r.oscillator_strengths[0] == 0
            assert not r.diagnostics.full_space
            assert _check_cis(mf, 2).diagnostics.boundary_degenerate
    _check_stability(mf)


def test_small_spaces():
    mf = _mf('am1_h2_s_1')
    r = _check_cis(mf, 1)
    assert r.diagnostics.full_space
    assert r.diagnostics.guard_energies.size == 0
    _check_stability(mf)


@pytest.mark.parametrize('degenerate', [True, False])
def test_hidden_collective_states(degenerate):
    """The exact low manifold has no support on any low-diagonal basis vector."""
    class Hidden:
        xp = np
        block_size = 8
        size = 200

        def __call__(self, x):
            return x @ h

    # Pure smallest-diagonal starts would all have zero residual and miss
    # the six lowest roots in the disjoint high-diagonal block.
    h = np.diag(np.r_[np.linspace(.2, .6, 50), np.linspace(1., 10., 150)])
    q, _ = np.linalg.qr(np.random.default_rng(33).normal(size=(150, 6)))
    p = np.eye(150)-q @ q.T
    e = np.full(6, -.1) if degenerate else np.linspace(-.1, -.001, 6)
    h[50:, 50:] = p @ h[50:, 50:] @ p+(q*e) @ q.T
    assert min(h.diagonal()[50:]) > .6
    values, x, info = _iterate(Hidden(), h.diagonal(), 4, 6, max_cycle=120, max_space=48,
                               nguess=18, tol=1e-9, seed=8731, workspace_mb=0.)
    assert_allclose(values, e[:4], atol=1e-12, rtol=0)
    assert np.linalg.norm(x[:50]) < 1e-8
    assert info.boundary_degenerate == degenerate
    assert info.restarts > 0 and not info.full_space


def test_no_dense_fallback(monkeypatch):
    mf = _mf('1_benzene')

    def forbidden(*args, **kwargs):
        pytest.fail('a dense response or an MO ERI was requested')

    monkeypatch.setattr(mf, '_mo_eri', forbidden)
    monkeypatch.setattr(ndo_post, '_response', forbidden)
    mf.max_memory = 3.
    with pytest.raises(MemoryError, match='dense'):
        mf.cis(2)
    r = mf.cis(2, solver='davidson', block_size=2, max_space=30, nguess=9)
    info = r.diagnostics
    assert info.peak_space <= 30 < info.dimension and info.initial_space == 9
    assert info.workspace_mb <= mf.max_memory and info.block_size <= 2
    single = mf.cis(1, solver='davidson', guard_roots=0)
    assert single.diagnostics.boundary_degenerate is None
    assert not single.diagnostics.guard_residuals.size
    assert mf.stability(solver='davidson').diagnostics.peak_space <= 48
    mf.max_memory = .001
    with pytest.raises(MemoryError, match='Davidson'):
        mf.stability(solver='davidson')


def test_polyene_archive_and_spin_breaking_curvature():
    # A real negative spin-breaking mode should reproduce the physical
    # curvature on a finite, unrestricted determinant path.
    data = bench.case('zindo12', 'cpu')
    bench.verify(data, json.loads(bench.ARCHIVE.read_text()))
    mf = NDO(bench.molecule(12, False), 'ZINDO/S').run()
    mode = mf.stability(spin_breaking=True, solver='davidson')
    assert not mode.stable
    uhf = NDO(mf.mol, 'ZINDO/S', unrestricted=True)
    step = .001
    sides = [uhf.energy_tot(mode.perturbed_density(mf, x)) for x in (-step, step)]
    assert abs((sum(sides)-2*mf.e_tot)/step**2-mode.curvature) < 2e-6


def test_explicit_failure():
    mf = _mf('1_benzene')
    with pytest.raises(DavidsonConvergenceError, match='unresolved') as exc:
        mf.cis(3, solver='davidson', max_cycle=1)
    err = exc.value
    assert err.diagnostics.iterations == 1
    assert len(err.energies) == 5
    assert_allclose(err.unresolved, np.arange(1, 6))
    with pytest.raises(ValueError, match='solver'):
        mf.stability(solver='guess')
    with pytest.raises(ValueError, match='iterative'):
        mf.cis(1, tol=1e-5)
    with pytest.raises(ValueError, match='nroots'):
        mf.cis(solver='davidson')
    for opts in [dict(max_space=4), dict(nguess=3), dict(block_size=False), dict(tol=np.nan),
                 dict(max_cycle=0), dict(nguess=80), dict(guard_roots=-1), dict(seed=-1)]:
        with pytest.raises(ValueError):
            mf.cis(2, solver='davidson', **opts)


@pytest.mark.parametrize('key', ['am1_h2_s_1', 'zindo-s_cu2cl2p_u_1', 'pm3_fo_s_2',
                                 '1_fecl2', '1_benzene'])
def test_gpu(key):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('No CUDA device')
    mf = _mf(key, 'gpu')
    _actions(mf)
    roots = 1 if key == 'am1_h2_s_1' else 4
    _check_cis(mf, roots)
    if mf.unrestricted:
        _check_cis(mf, 1, frozen=min(mf.nelec))
    else:
        _check_cis(mf, roots, singlet=False)
    _check_stability(mf)
