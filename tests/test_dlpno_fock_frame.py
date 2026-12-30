"""Independent dense systems and packed-adjoint checks for virtual Fock response."""
import numpy as np
import pytest

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.fock_frame import (_packed, frame, prefix_space, quotient,
                                           retained_space, triples_quotient)
from electrolites.dlpno.open_adjoint import OpenAdjoint


def backend(device):
    if device == 'cpu':
        return np
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    return cp


def host(x):
    return x.get() if hasattr(x, 'get') else np.asarray(x)


def dense(focks, rhs, shift):
    """Solve an independent Kronecker sum in the original oriented frame."""
    h = shift*np.eye(rhs.size)
    for k, f in enumerate(focks):
        left = int(np.prod(rhs.shape[:k]))
        right = int(np.prod(rhs.shape[k+1:]))
        h -= np.kron(np.kron(np.eye(left), f), np.eye(right))
    return np.linalg.solve(h, rhs.ravel()).reshape(rhs.shape)


def tensor(a, index, n):
    """Matrix view of tensor index against the remaining indices."""
    return np.moveaxis(a, index, 0).reshape(n, -1)


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('rank', [2, 3])
def test_dense_kronecker_reference(rank, device):
    """Test the symmetric matrix pullback, including off-diagonal directions."""
    xp = backend(device)
    rng = np.random.default_rng(71+rank)
    gaps = np.array([0., 1.e-13, 1.e-9, 0.2])
    f, r, df = [], [], []
    for n in ([3, 4] if rank == 2 else [3]):
        rot = np.linalg.qr(rng.normal(size=(n, n)))[0]
        w = np.linspace(.25, 1., n)+np.zeros((len(gaps), 1))
        w[:, 1] = w[:, 0]+gaps
        f.append((rot*w[:, None, :]) @ rot.T)
        t = rng.normal(size=(n, n))
        df.append(t+t.T)
        r.append(ad.Variable(xp.asarray(f[-1])))
    shape = (len(gaps), 3, 4) if rank == 2 else (len(gaps), 3, 3, 3)
    shifts = np.array([-.5, -.7, -.8, -1.])
    a, b = rng.normal(size=(2, *shape))
    shift = ad.Variable(xp.asarray(shifts))
    k = ad.Variable(xp.asarray(a))
    left, u = frame(r[0])
    if rank == 2:
        right, v = frame(r[1])
        y = quotient(u.swapaxes(-1, -2) @ k @ v, shift, left, right)
        z = u.swapaxes(-1, -2) @ xp.asarray(b) @ v
        operands = (0, 1)
    else:
        expr = 'xabc,xai,xbj,xck->xijk'
        y = triples_quotient(ad.einsum(expr, k, u, u, u), shift, left)
        z = xp.einsum(expr, xp.asarray(b), u, u, u)
        operands = (0, 0, 0)
    bars = list(map(host, ad.gradients((y*z).sum(), [k, shift, *r])))
    for i in range(len(gaps)):
        blocks = [f[j][i] for j in operands]
        t = dense(blocks, a[i], shifts[i])
        lam = dense(blocks, b[i], shifts[i])
        expected = [np.zeros_like(x[i]) for x in f]
        for ax, j in enumerate(operands):
            n = a[i].shape[ax]
            block = tensor(lam, ax, n) @ tensor(t, ax, n).T
            expected[j] += (block+block.T)*.5
        np.testing.assert_allclose(bars[0][i], lam, rtol=0., atol=2e-12)
        assert abs(bars[1][i]+(lam*t).sum()) < 2e-12
        for bar, ex in zip(bars[2:], expected):
            np.testing.assert_allclose(bar[i], ex, rtol=0., atol=2e-12)

        def energy(h):
            pert = [f[j][i]+h*df[j] for j in operands]
            return (dense(pert, a[i], shifts[i])*b[i]).sum()

        slope = sum((bar[i]*d).sum() for bar, d in zip(bars[2:], df))
        p, q = [(energy(h)-energy(-h))/(2*h) for h in (2.e-4, 1.e-4)]
        assert abs(slope-(4*q-p)/3) < 2.e-9


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_packed_implicit_roots(device):
    """Singles plus triangular residuals, full pairs and ragged triples."""
    xp = backend(device)
    rng = np.random.default_rng(527)
    layout = [(0, 3, 1), (0, 3, 'lower'), (1, 3, 2), (2, 3, 2),
              (3, 2, 3), (4, 2, 3), (5, 3, 3), (6, 0, 3)]
    z, t, expected = [], [], {}
    for key, n, kind in layout:
        shape = (n, n) if kind == 'lower' else (n,)*kind
        y, x = rng.normal(size=(2, *shape))
        if kind == 'lower':
            ii = np.tril_indices(n)
            z.append(y[ii])
            t.append(x[ii])
            y = np.tril(y)
            x = np.tril(x)+np.tril(x, -1).T
        else:
            z.append(y.ravel())
            t.append(x.ravel())
        h = np.zeros((n, n))
        for index in np.ndindex(shape):
            for axis, j in enumerate(index):
                for k in range(n):
                    h[j, k] += y[index]*x[index[:axis]+(k,)+index[axis+1:]]
        np.fill_diagonal(h, 0.)
        expected[key] = expected.get(key, 0.)+h
    targets = {k: xp if k % 2 else np for k in expected}
    for seed_xp, vector_xp, cap in ((xp, xp, 1 << 25), (np, xp, 1), (xp, np, 1)):
        got = _packed(layout, seed_xp.asarray(np.concatenate(z)), vector_xp.asarray(np.concatenate(t)),
                      targets, limit=cap)
        for key in expected:
            np.testing.assert_allclose(host(got[key]), expected[key], rtol=0., atol=5e-13)
    with pytest.raises(ValueError, match='layout'):
        _packed(layout, np.concatenate(z)[1:], np.concatenate(t), targets)


def test_only_tied_triplets_restore_parent_classification():
    """The strong count must match, and only the degenerate boundary can swap."""
    replay = object.__new__(OpenAdjoint)
    replay.trip = [(0, 0, 1), (0, 0, 2), (1, 1, 2)]
    replay.opt = dict(T_CUT_TNO_STRONG_SCALE=1., T_CUT_TNO_WEAK_SCALE=100.)
    replay.e_ijk = np.array([-.85, -.08, -.08])
    replay._parent_scale = np.array([1., 100., 1.])
    replay.sort_triplets(replay.e_ijk.sum())
    np.testing.assert_array_equal(replay.tno_scale, [1., 100., 1.])
    replay._parent_scale = np.ones(3)
    replay.sort_triplets(replay.e_ijk.sum())
    np.testing.assert_array_equal(replay.tno_scale, [1., 1., 100.])
    replay._parent_scale = np.array([1., 100., 1.])
    replay.e_ijk[-1] += 1e-6
    replay.sort_triplets(replay.e_ijk.sum())
    np.testing.assert_array_equal(replay.tno_scale, [1., 1., 100.])


def test_closed_triplet_replay_checks_parent_labels():
    from types import SimpleNamespace
    from electrolites.dlpno.adjoint import _sort_triplets
    from electrolites.dlpno.ref_rhf import RefDLPNO
    trip = [(0, 0, 1), (0, 0, 2), (1, 1, 2)]
    parent = SimpleNamespace(trip=trip, tno_scale=np.array([1., 100., 1.]),
                             strong_trip=np.array([True, False, True]))
    replay = SimpleNamespace(_base=parent, trip=trip,
                             opt=dict(T_CUT_TNO_STRONG_SCALE=1., T_CUT_TNO_WEAK_SCALE=100.),
                             e_ijk=np.array([-.85, -.08, -.08]))
    _sort_triplets(RefDLPNO.sort_triplets, replay, replay.e_ijk.sum())
    np.testing.assert_array_equal(replay.tno_scale, parent.tno_scale)
    np.testing.assert_array_equal(replay.strong_trip, parent.strong_trip)
    parent.trip = trip[::-1]
    _sort_triplets(RefDLPNO.sort_triplets, replay, replay.e_ijk.sum())
    np.testing.assert_array_equal(replay.tno_scale, [1., 1., 100.])
    np.testing.assert_array_equal(replay.strong_trip, [True, True, False])


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_internal_occupations_and_real_cut(device):
    """Resolved and unresolved internal gaps with a nonzero subspace derivative."""
    xp = backend(device)
    rng = np.random.default_rng(772)
    u = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    # Occupations of the BH3/STO-3G triplet. The central gap of 1.9e-17
    # is slightly larger than the scale-aware eigensolver tolerance.
    w = np.array([.0005089028066091583, .00040093591569991265,
                  .0004009359156998936, .0000737848298335577])
    w = np.array([w, w[[0, 1, 1, 3]]])*1e3
    matrices = (u*w[:, None, :]) @ u.T
    d = ad.Variable(xp.asarray(matrices))
    vectors = xp.asarray(np.stack([u, u]))
    a = rng.normal(size=(4, 4))
    a += a.T
    perturbation = rng.normal(size=(4, 4))
    perturbation += perturbation.T
    with pytest.raises(ValueError, match='degenerate'):
        retained_space(d, xp.asarray(w), vectors, 2)
    for n in (1, 3, 4):
        x = retained_space(d, xp.asarray(w), vectors, n)
        p = x @ x.transpose((0, 2, 1))
        grad = host(ad.gradients((p*xp.asarray(a)).sum(), [d])[0])
        for i, matrix in enumerate(matrices):
            def value(h):
                v = np.linalg.eigh(matrix+h*perturbation)[1][:, -n:]
                return np.sum((v @ v.T)*a)

            fd = [(value(h)-value(-h))/(2*h) for h in (2e-5, 1e-5)]
            slope = (grad[i]*perturbation).sum()
            assert abs(slope-(4*fd[1]-fd[0])/3) < 2e-8
            if n == 4:
                assert not np.any(grad[i])
            else:
                assert abs(slope) > .01
            # The spin-orbital energy sees the entire frame *before* the
            # cut. In particular the discarded prefix can carry a source.
            leaf = ad.Variable(xp.asarray(matrix))
            full, select = prefix_space(leaf, xp.asarray(w[i]), xp.asarray(u))
            drop = full[:, n:]
            term = (drop @ drop.T*xp.asarray(a)).sum()
            kept = select(n)
            cost = 2*(kept @ kept.T*xp.asarray(a)).sum()+term
            got = host(ad.gradients(cost, [leaf])[0])
            np.testing.assert_allclose(got, grad[i], atol=2e-12, rtol=0.)
            with pytest.raises(RuntimeError, match='single cut'):
                select(n)


@pytest.mark.parametrize('name,delta', [('bh3', 1e-12), ('ch3', .05)])
def test_broken_symmetry_slope_and_rotation(name, delta):
    from benchmarks.dlpno_fock import evaluate
    row = evaluate(name, delta=delta, slope=True, rotate=True, complete=True)
    assert abs(row['error']) < 2e-8
    assert row['rotation'] < 1e-8
    assert abs(row['rotation_energy']) < 1e-8
