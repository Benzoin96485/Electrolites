"""Independent generalized eigenpairs, IPEA shifts and rank boundaries."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf
from scipy.linalg import eigh

from electrolites import caspt2_gpu as C
from electrolites.fic_nevpt2_gpu import FICNEVPT2


def device(backend):
    if backend == 'cpu':
        return np
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    return cp


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('scale', [False, True])
@pytest.mark.parametrize('mode', ['identity', 'rotation', 'rectangular'])
def test_generalized(backend, mode, scale):
    xp = device(backend)
    rng = np.random.default_rng(20445)
    m, k = 29, 21 if mode == 'rectangular' else 29
    r = rng.normal(size=(m, 2*m))
    s = r @ r.T
    b = rng.normal(size=(m, m))
    b += b.T
    tr = np.eye(m) if mode == 'identity' else np.linalg.qr(r[:, :k])[0].T
    shift = rng.normal(size=k)
    f = None if mode == 'identity' else tr
    out, w = C._metric_projection(s, b, f, shift, (1.e-8, scale, 1.e-10), xp)
    assert C.array_module(out) is xp
    # Solve the definite pencil directly after the rectangular rotation.
    a, g = tr @ b @ tr.T, tr @ s @ tr.T
    a += np.diag(shift * np.diag(g))
    ref = eigh(a, g, eigvals_only=True)
    W = C.host(out)
    u = tr @ W
    assert_allclose(ref, w, atol=2.e-13, rtol=0.)
    assert_allclose(W.T @ s @ W, np.eye(k), atol=2.e-13)
    assert_allclose(a @ u, (g @ u)*w, atol=2.e-12)


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_null_spaces_and_boundary(backend):
    xp = device(backend)
    pt = object.__new__(C.CASPT2)
    pt.metric_blocks = []
    pt.metric_backend = pt.backend = backend
    s = np.diag([1., 0., -1.e-14, 1.e-6, 1.001e-6, .999e-6])
    b = np.diag(np.arange(1., 7.))
    x, w = pt._metric_basis('C', s, b, np.eye(6), None, (1.e-6, False, 0.))
    assert C.array_module(x) is np
    assert pt.metric_blocks[-1]['rechecked'] == (xp is not np)
    assert len(w) == 2
    assert_allclose(x.T @ s @ x, np.eye(2), atol=1.e-13)
    z, w = pt._metric_basis('A', s*0, b, np.eye(6), None, (1.e-8, True, 0.))
    assert z.shape == (6, 0) and w.shape == (0,)
    assert C.array_module(z) is xp
    x = C.orthonormal_basis(xp.asarray(s), scaled=True, dthresh=1.e-6)
    assert x.shape == (6, 2)
    assert_allclose(C.host(x).T @ s @ C.host(x), np.eye(2), atol=1.e-13)


def reference(n=4):
    mol = gto.M(atom=[('H', (0., .1*(i % 2), .77*i)) for i in range(n+2)],
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    mc = mcscf.CASCI(mf, n, n)
    mc.kernel()
    assert mc.converged
    return mc


def test_empty_classes_and_settings():
    pt = FICNEVPT2(reference(), nfrozen=1, backend='cpu')
    pt.kernel()
    assert set(pt._block_cache) == {'C', 'F'}
    assert all(bl['backend'] == 'cpu' for bl in pt.metric_blocks)
    assert all(pt.e_class[c] == pt.e_class_sc[c] == 0. for c in 'ABDEGH')
    for pt.metric_backend in ('unknown', 'gpu'):
        with pytest.raises(ValueError, match='metric_backend'):
            pt.kernel()
        assert not pt.converged and not pt.metric_blocks


@pytest.mark.parametrize('kind', ['CASPT2', 'CASPT2-K', 'FIC', 'blocks'])
def test_gpu_molecule(kind):
    device('gpu')
    mc = reference()
    if kind.startswith('CAS'):
        from electrolites.caspt2k import CASPT2K
        pt = C.CASPT2(mc) if kind == 'CASPT2' else CASPT2K(mc)
        pt.backend = 'gpu'
        pt.shift = .2
        if kind == 'CASPT2':
            pt.ipea = .25
    else:
        pt = FICNEVPT2(mc)
        if kind == 'blocks':
            pt.h_class, pt.h_block_size = 'blocks', 2
    results = []
    ranks = []
    for backend in ('cpu', 'gpu'):
        pt.metric_backend = backend
        pt.kernel()
        assert pt.converged and pt.metric_blocks
        assert any(b['backend'] == backend for b in pt.metric_blocks)
        ranks.append([(b['name'], b['rank']) for b in pt.metric_blocks])
        results.append([pt.e_tot, *pt.e_class.values()])
        if hasattr(pt, 'e_class_sc'):
            results[-1] += list(pt.e_class_sc.values())
    assert ranks[0] == ranks[1]
    assert_allclose(*results, atol=1.e-9, rtol=0.)
