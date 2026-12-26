"""Matrix-free valence CIS gradients, independent displacements and failure gates."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto

from benchmarks.ndo_cis_grad import ARCHIVE, model, native_difference
from benchmarks.ndo_davidson import molecule
from benchmarks.znddo import determinant
from electrolites import ndo_cis_grad, ndo_post
from electrolites._ndo_zvector import _cg
from electrolites.ndo_cis_grad import CISResponseError
from electrolites.ndo_davidson import DavidsonConvergenceError
from electrolites.znddo import ZNDDO

DATA = json.loads(ARCHIVE.read_text())
KEYS = [
    'cndo-1_wat_s_1', 'cndo-2_wat_t_1', 'cndo-s_watp_u_1', 'indo-1_wat_s_1',
    'indo-2_wat_t_1', 'indo-s_nh2_u_2', 'zindo-1_fo_t_2', 'zindo-2_watp_u_1',
    'zindo-s_cu2cl2p_u_1', 'mndo_wat_t_1', 'am1_nh2_u_2', 'pm3_fo_s_2',
    'pm3_fo_t_2', 'znddo-1_scf3_s_1', 'znddo-1_cu2cl2_t_1', 'znddo-2_watp_u_1']


def _options(key, window):
    _, _, spin, root = key.split('_')
    options = dict(root=int(root), singlet=False if spin == 't' else None)
    if window:
        options.update(frozen=1, nvir=2)
    return options


def _compare(mf, opts):
    ref = mf.cis_gradient(**opts)
    value = mf.cis_gradient(solver='davidson', **opts)
    assert ref.diagnostics is None
    info = value.diagnostics
    assert info.cg_iterations <= info.cg_matvecs
    assert value.response_residual <= info.cg_threshold
    assert info.internal.dimension == sum(n*(mf.nao-n) for n in mf._occupied)
    assert info.cis.dimension <= info.internal.dimension
    assert (info.spin_breaking is None) == mf.unrestricted
    for key in ('e_tot', 'e_exc', 'curvature', 'spin_square', 'response_density',
                'unrelaxed_gradient', 'response_gradient', 'gradient'):
        assert_allclose(getattr(value, key), getattr(ref, key), rtol=0, atol=1e-9)
    if not mf.unrestricted:
        assert abs(value.spin_breaking_curvature-ref.spin_breaking_curvature) < 1e-10
    return value


@pytest.mark.parametrize('key', KEYS)
@pytest.mark.parametrize('window', [True, False])
def test_iterative_derivative(key, window):
    mf = model(DATA, key).run()
    opts = _options(key, window)
    value = _compare(mf, opts)
    # Displaced energies use full dense diagonalization with explicit root tracking.
    direction, fd = native_difference(mf, **opts)
    assert abs(np.sum(value.gradient*direction)-fd) < 1e-8
    assert_allclose(value.gradient.sum(axis=0), 0., atol=5e-13)


def test_no_dense_hessian(monkeypatch):
    mf = ZNDDO(molecule(12, False), 'ZNDDO/1').run()
    mf.max_memory = 16.
    with pytest.raises(MemoryError):
        mf.cis_gradient()

    def forbidden(*args, **kwargs):
        pytest.fail('explicit MO integrals or dense response requested')

    monkeypatch.setattr(ndo_post, '_response', forbidden)
    monkeypatch.setattr(ndo_cis_grad, '_response', forbidden)
    monkeypatch.setattr(mf, '_mo_eri', forbidden)
    for opts in [{}, {'singlet': False, 'nvir': 4, 'frozen': 2}]:
        g = mf.cis_gradient(solver='davidson', **opts)
        d = g.diagnostics
        assert d.cg_iterations > 1
        assert not d.internal.full_space and not d.spin_breaking.full_space
        assert d.internal.workspace_mb <= mf.max_memory
        assert d.internal.dimension == 961
    with pytest.raises(DavidsonConvergenceError):
        mf.cis_gradient(solver='davidson', max_cycle=1)


def test_zero_and_unconverged_response():
    h2 = model(DATA, 'am1_h2_s_1').run()
    g = _compare(h2, {})
    assert g.diagnostics.cg_iterations == 0
    assert np.isinf(g.root_gap)
    mf = model(DATA, 'pm3_fo_s_2').run()
    with pytest.raises(CISResponseError, match='did not converge') as exc:
        mf.cis_gradient(solver='davidson', max_cg=1)
    assert exc.value.iterations == 1
    assert exc.value.residual > exc.value.threshold
    for arguments in (dict(max_cg=0), dict(max_cg=False), dict(residual_tol=np.nan),
                      dict(residual_tol=True), dict(residual_tol=-1.)):
        with pytest.raises(ValueError):
            mf.cis_gradient(solver='davidson', **arguments)
    with pytest.raises(ValueError, match='iterative'):
        mf.cis_gradient(residual_tol=1e-10)


def test_real_stability_and_degeneracy():
    def state(atom, spin=0):
        return ZNDDO(gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)).run()

    co = state('C 0 0 0; O 0 0 1.14')
    with pytest.raises(ValueError, match='near-degenerate'):
        co.cis_gradient(solver='davidson')
    with pytest.raises(ValueError, match='window splits'):
        co.cis_gradient(nvir=1, solver='davidson')
    with pytest.raises(ValueError, match='spin breaking'):
        state('H 0 0 0; H 0 0 2').cis_gradient(solver='davidson')
    with pytest.raises(ValueError, match='singular'):
        state('O 0 0 0; H 0 0 .97', 1).cis_gradient(2, solver='davidson')
    key = 'zindo-s_scf2_u_1'
    mf = model(DATA, key)
    seed, _ = determinant(mf, DATA['cases'][key]['strict'])
    mf.kernel(seed, mom=True)
    with pytest.raises(ValueError, match='nonpositive'):
        mf.cis_gradient(solver='davidson')


def test_resolved_but_near_singular_limits():
    # Break T_d slightly. The first two singlets have a positive gap
    # that is too small for the default derivative threshold.
    atom = 'C 0 0 0; H .6000001 .6 .6; H -.6 -.6 .6; H -.6 .6 -.6; H .6 -.6 -.6'
    mf = ZNDDO(gto.M(atom=atom, basis='sto-3g', verbose=0)).run()
    roots = mf.cis(2, solver='davidson', tol=1e-11)
    assert 1e-8 < roots.energies[1]-roots.energies[0] < 3e-8
    with pytest.raises(ValueError, match='near-degenerate'):
        mf.cis_gradient(solver='davidson')

    # Just before the H2 spin-breaking bifurcation the RHF curvature is
    # still positive, but its *unscaled* eigenvalue is below 1e-7 Eh.
    mol = gto.M(atom='H 0 0 0; H 0 0 1.22600853409', basis='sto-3g', verbose=0)
    mf = ZNDDO(mol).run()
    mode = mf.stability(solver='davidson', spin_breaking=True)
    assert 0 < mode.curvature/4 < 1e-7
    with pytest.raises(ValueError, match='spin breaking'):
        mf.cis_gradient(solver='davidson')


def test_cg_preconditioning_and_indefinite_curvature():
    class Matrix:
        xp = np

        def __call__(self, rows):
            return rows @ h

    rng = np.random.default_rng(710)
    x = rng.normal(size=(11, 11))
    h = x.T @ x+.05*np.eye(11)
    b = rng.normal(size=11)
    z, _, _ = _cg(Matrix(), h.diagonal(), b, 1e-11, max_cg=50)
    assert_allclose(z, np.linalg.solve(h, -b), rtol=0, atol=1e-10)
    h = np.array([[1., 2.], [2., 1.]])
    with pytest.raises(CISResponseError, match='curvature'):
        _cg(Matrix(), h.diagonal(), np.array([1., -1.]), 1e-11, max_cg=3)
    with pytest.raises(CISResponseError, match='diagonal'):
        _cg(Matrix(), np.zeros(2), np.ones(2), 1e-11, max_cg=3)


@pytest.mark.parametrize('key', ['zindo-s_cu2cl2p_u_1', 'pm3_fo_t_2', 'znddo-1_scf3_s_1'])
def test_gpu(key):
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('No CUDA device')
    cpu = model(DATA, key).run()
    gpu = model(DATA, key, 'gpu').run()
    for window in [False, True]:
        opts = _options(key, window)
        g = _compare(gpu, opts)
        ref = cpu.cis_gradient(**opts)
        assert_allclose(g.gradient, ref.gradient, rtol=0, atol=2e-9)
