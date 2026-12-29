"""Control projected class H without paired exchange channels."""

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_ordered as ordered
from electrolites.dlpno_nevpt2 import dlpno_nevpt2


@pytest.mark.parametrize("overlap_mb", [0, 0.0003, 5])
def test_ordered_missing_pairs(overlap_mb):
    # A tiny directly assembled Kronecker sum with asymmetric PNO ranks.
    rng = np.random.default_rng(29)
    nc, nv = 3, 5
    fc = np.diag([-1.5, -1.1, -0.9])
    fc[0, 1] = fc[1, 0] = -0.06
    fc[0, 2] = fc[2, 0] = 0.025
    fc[1, 2] = fc[2, 1] = 1e-6
    f = rng.normal(size=(nv, nv))
    fv = f.T @ f + np.eye(nv)
    spaces, blocks, rhs, embeddings = {}, {}, {}, {}
    for i, j, r in [(0, 0, 4), (1, 1, 3), (2, 2, 1), (0, 1, 2), (1, 2, 3)]:
        p = np.linalg.qr(rng.normal(size=(nv, r)))[0]
        k = rng.normal(size=(r, r))
        if i == j:
            k = k + k.T
        for a, b, z in [(i, j, k), (j, i, k.T)]:
            spaces[a, b] = p
            blocks[a, b] = p.T @ fv @ p
            rhs[a, b] = z
            embeddings[a, b] = np.kron(
                np.eye(nc**2)[:, a * nc + b : a * nc + b + 1], np.kron(p, p)
            )
    u = np.hstack(list(embeddings.values()))
    w = np.hstack([x.ravel() for x in rhs.values()])
    left = np.hstack([(2 * x - x.T).ravel() for x in rhs.values()])
    screened = np.where(abs(fc) >= 1e-5, fc, 0.0)
    occupied = np.kron(screened, np.eye(nc)) + np.kron(np.eye(nc), screened)
    virtual = np.kron(fv, np.eye(nv)) + np.kron(np.eye(nv), fv)
    h = np.kron(np.eye(nc**2), virtual) - np.kron(occupied, np.eye(nv**2))
    x = np.linalg.solve(u.T @ h @ u, -w)
    expected = x @ left
    result = ordered.solve_ordered(fc, spaces, blocks, rhs, 1e-5, overlap_mb)
    assert result["overlap_bytes"] <= overlap_mb * 1e6
    assert result["transpose_error"] < 1e-13
    assert result["ordered_entries"] == len(x)
    assert abs(result["projected"] - expected) < 1e-12


@pytest.mark.parametrize("tag", ["Default", "Projection", "GlobalRank"])
def test_ordered_water_ri(tag):
    case = ordered.archive.load_archive("separation")["x9.5"]
    mc = ordered.archive.reference(case)
    options = ordered.archive.water.options(tag)
    result = dlpno_nevpt2(mc, nfrozen=case["nfrozen"], return_spaces=True, **options)
    mkn = options.get("t_cut_mkn", 1e-3)
    ref = ordered.audit(mc, result, mkn, seed=None)
    rotated = ordered.audit(mc, result, mkn)
    assert abs(ref["difference"]) < 1e-11
    assert abs(rotated["difference"]) < 1e-11
    assert abs(rotated["norm"] - ref["norm"]) < 1e-11
    assert ref["links"] > 0
    assert ref["ordered_entries"] > 0
