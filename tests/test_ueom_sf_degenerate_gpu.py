"""Genuine spin-flip eigenvalue multiplicities with fitted DF-UCCSD on GPU."""
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ueom_sf_degenerate as bench
from benchmarks import ueom_sf_projected as probe
from electrolites import ueom_sf_degenerate as sf
from electrolites import ueom_sf_grad as isolated

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


RECORDS = json.loads(bench.ARCHIVE.read_text())


def check(mc, case, result):
    r = result
    stats = bench.compare(mc.mol, mc.mo_coeff, r, RECORDS[case])
    for kind in ('gradient', 'density'):
        assert stats[kind][-1] < 1.e-7 and stats['parent_'+kind] < 1.e-7
    assert max(stats[k] for k in ('translation', 'torque', 'reconstruction')) < 2.e-8
    assert r.gap > 1.e-3 and r.spread < 1.e-9 and r.sector == 'SF'
    assert max(*r.right_residual, *r.left_residual) < 1.e-8
    assert_allclose(r.left @ r.right.T, np.eye(len(r.indices)), atol=1.e-9, rtol=0)
    assert_allclose(r.dm1_matrix, r.dm1_matrix.swapaxes(-1, -2), atol=2.e-10, rtol=0)
    assert_allclose(np.trace(r.mean_dm1, axis1=-2, axis2=-1),
                    np.array(mc.mol.nelec)+[r.delta_ms, -r.delta_ms], atol=2.e-9, rtol=0)
    with pytest.raises(ValueError, match='split'):
        r.branch_gradients(np.zeros_like(r.mean_gradient))
    if len(r.indices) == 2:
        slopes, axes = r.branching_plane()
        q = axes.reshape(2, -1)
        assert_allclose(q @ q.T, np.eye(2), atol=1.e-12, rtol=0)
        for vec in bench.directions(mc.mol):
            assert_allclose(np.linalg.norm(slopes*(q @ vec.ravel())),
                            np.ptp(r.slopes(vec)), atol=2.e-8, rtol=0)
    else:
        with pytest.raises(ValueError, match='exactly two'):
            r.branching_plane()
    for d in bench.directions(mc.mol):
        assert_allclose(r.slopes(d)-np.sum(d*r.reference_gradient),
                        r.slopes(d, relative=True), atol=2.e-10, rtol=0)
        assert_allclose(r.branch_gradients(d).mean(axis=0), r.mean_gradient,
                        atol=2.e-10, rtol=0)


def check_basis(a, b):
    # Independently solved eigenspaces need not pick the same axes.
    s = a.left @ b.right.T
    assert_allclose(s.T @ a.right, b.right, atol=2.e-8, rtol=0)
    assert_allclose(s @ b.left, a.left, atol=2.e-8, rtol=0)
    for key in ('gradient_matrix', 'dm1_matrix', 'relative_gradient_matrix',
                'difference_dm1_matrix'):
        transformed = np.einsum('ai,ij...,jb->ab...', np.linalg.inv(s), getattr(a, key), s)
        assert_allclose(transformed, getattr(b, key), atol=3.e-8, rtol=0)
    assert_allclose(a.mean_gradient, b.mean_gradient, atol=3.e-8, rtol=0)
    assert_allclose(a.mean_dm1, b.mean_dm1, atol=3.e-8, rtol=0)


def test_triplet_sectors_and_rejections():
    case = 'h3'
    mc = bench.device(case)
    eris = mc.ao2mo()
    old = eris.ovov
    p = mc.eomsf_pairs(6)
    ids = (0, 1)
    with patch.multiple(mc, l1=mc.t1, l2=mc.t2):
        minus = sf.kernel(mc, ids)
        mixed = sf.from_pairs(mc, p, ids, basis=[[1.2, -.6], [.1, .7]])
        plus = sf.from_pairs(mc, p, ids, delta_ms=1)
        assert mc.l1 is mc.t1 and mc.l2 is mc.t2
        assert mc._eris is eris and eris.ovov is old and not hasattr(mc, '_grad_ecorr')
    for r in (minus, plus, mixed):
        check(mc, case, r)
        assert r.nsearched == r.dimension == 3
    expected, gaps = bench.triangle_splitting()
    q = expected.reshape(2, -1)
    for r in (minus, plus, mixed):
        slopes, axes = r.branching_plane()
        u = axes.reshape(2, -1)
        assert_allclose(u.T @ u, q.T @ q, atol=2.e-8, rtol=0)
        assert_allclose(np.full_like(gaps, slopes[0]), gaps, atol=2.e-8, rtol=0)
        assert_allclose(slopes[0], slopes[1], atol=2.e-8, rtol=0)
    check_basis(minus, mixed)
    assert_allclose(minus.mean_dm1, plus.mean_dm1[::-1], atol=2.e-9, rtol=0)
    for d in bench.directions(mc.mol):
        assert_allclose(minus.slopes(d), plus.slopes(d), atol=2.e-9, rtol=0)
    with pytest.raises(ValueError, match='not degenerate'):
        sf.kernel(mc, (1, 2))
    with pytest.raises(ValueError, match='exceed'):
        sf.kernel(mc, (2, 3))
    with pytest.raises(ValueError, match='isolated root'):
        isolated.from_pairs(mc, p)
    forged = replace(p, energies=p.energies+.01, left_energies=p.left_energies+.01)
    with pytest.raises(RuntimeError, match='spin-flip residual'):
        sf.from_pairs(mc, forged, ids)
    with patch.object(mc, 'max_memory', .00001), pytest.raises(MemoryError):
        sf.from_pairs(mc, p, ids)
    with patch.object(mc, 'converged', False), pytest.raises(RuntimeError, match='converge'):
        sf.kernel(mc, ids)


@pytest.mark.parametrize('case,delta', [('ch3_ro', 1), ('ch3', -1), ('ch4_df', -1)])
def test_complete_vs_truncated_and_ordered_responses(case, delta):
    mc = bench.device(case)
    ids = dict(bench.CASES[case][3])[delta]
    direct = sf.kernel(mc, ids, delta_ms=delta)
    p = mc.eomsf_pairs(ids[-1]+2, delta_ms=delta, conv_tol=1.e-12)
    s = np.eye(len(ids))
    s[0, :2] = (1.6, -.45)
    rotated = sf.from_pairs(mc, p, ids, delta_ms=delta, basis=s)
    assert direct.nsearched == direct.dimension
    assert rotated.nsearched < rotated.dimension
    assert np.max(abs(rotated.gradient_matrix-rotated.gradient_matrix.swapaxes(0, 1))) > 1.e-4
    for r in (direct, rotated):
        check(mc, case, r)
    check_basis(direct, rotated)
    if case == 'ch3_ro':
        # An independent CPU right action checks every entry in a basis
        # where the two off-diagonal elements differ appreciably.
        errors = probe.compare(case, np.asarray(mc.mo_coeff), rotated)
        assert max(x[-1] for x in errors.values()) < 1.e-7
