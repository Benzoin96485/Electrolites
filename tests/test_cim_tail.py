"""Independent dense Kronecker systems for batched CIM dipole adjoints."""
import numpy as np
import pytest

from electrolites._cim_tail import dipole_tail
from electrolites.dlpno import reverse as ad


def _data(rng):
    data = {}
    for i, n in enumerate((2, 3, 1, 3, 1, 2, 3, 3, 3, 1)):
        center = np.array([1.4*i, 1.5*np.cos(i), 1.2*np.sin(i)])
        # A repeated virtual energy within each domain is intentional.
        data[i] = (center, np.asarray(-.9+.4*rng.random()),
                   rng.normal(size=(3, n)), np.eye(n)*(.25+.2*rng.random()))
    near = abs(np.subtract.outer(np.arange(len(data)), np.arange(len(data)))) < 2
    return near, data


def _exact(x, near, weight):
    e = 0.
    for i, j in zip(*np.where(np.triu(~near, 1))):
        ri, fi, di, vi = x[i]
        rj, fj, dj, vj = x[j]
        dr = ri-rj
        distance = np.linalg.norm(dr)
        h = np.eye(3)-3*np.outer(dr, dr)/distance**2
        v = (di.T @ h @ dj).ravel()/distance**3
        d = np.kron(vi, np.eye(len(vj)))+np.kron(np.eye(len(vi)), vj)
        t = np.linalg.solve(d-(fi+fj)*np.eye(len(d)), v)
        e -= weight*v @ t
    return e


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('gpu', (False, pytest.param(True, marks=pytest.mark.skipif(
    not _gpu(), reason='requires a CUDA device'))))
@pytest.mark.parametrize('weight', (1., 4.))
def test_dipole_response_all_sources(gpu, weight):
    xp = np
    if gpu:
        import cupy as xp
    rng = np.random.default_rng(307)
    near, raw = _data(rng)
    data = {i: tuple(map(ad.Variable, entry)) for i, entry in raw.items()}
    nodes = [p for row in data.values() for p in row]
    stats = {}
    energy = dipole_tail(xp, near, data, weight, stats, 8000)
    bars = ad.gradients(energy, nodes)
    assert abs(float(energy.v)-_exact(raw, near, weight)) < 5e-13
    assert stats['tail_pairs'] == 36
    assert stats['largest_tail_batch'] > 1
    np.testing.assert_allclose(sum(bars[::4]), np.zeros(3), atol=3e-13)
    check = dipole_tail(xp, near, data, weight, stats, 8000, slab_bytes=1)
    assert stats['tail_pairs'] == stats['tail_blocks']
    for a, b in zip(bars, ad.gradients(check, nodes), strict=True):
        np.testing.assert_allclose(a, b, atol=5e-13, rtol=0.)
    for kind in range(4):
        delta = [rng.normal(size=a.shape) if p % 4 == kind else np.zeros_like(a)
                 for p, a in enumerate(bars)]
        if kind == 3:
            delta[3::4] = [.5*(d+d.T) for d in delta[3::4]]

        def displaced(h):
            x = {i: tuple(a+h*delta[4*i+p] for p, a in enumerate(row))
                 for i, row in raw.items()}
            return _exact(x, near, weight)

        h = 1e-5
        fd = (displaced(h)-displaced(-h))/(2*h)
        analytic = sum((a*b).sum() for a, b in zip(bars, delta))
        assert abs(fd-analytic) < 5e-9


def test_reject_invalid_fixed_dipole():
    near, raw = _data(np.random.default_rng(31))
    data = {i: tuple(map(ad.Variable, entry)) for i, entry in raw.items()}
    data[2][0].v[:] = data[0][0].v
    with pytest.raises(RuntimeError, match='dipole pair'):
        dipole_tail(np, near, data, 1., {}, 8000)
