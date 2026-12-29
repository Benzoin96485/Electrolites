"""Tiled H action tests with mixed ranks, graph sparsity and exchange."""

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_presets as archive
from electrolites._nevpt2_domains import Domain
from electrolites._nevpt2_h_projected import HProjection
from electrolites._nevpt2_pairs import Channels, Equation
from electrolites.dlpno_nevpt2 import dlpno_nevpt2


def random_h():
    rng = np.random.default_rng(120)
    nc, nv = 6, 11
    f = rng.normal(scale=0.01, size=(nc, nc))
    fc = f + f.T - np.eye(nc)
    model = Channels(
        np.zeros(2),
        np.array([[1.0, 1.0], [np.sqrt(3.0), -np.sqrt(3.0)]]) / 2,
        np.array([1, -1]),
        2,
        2,
    )
    eq = Equation("H", model, fc)
    for i in range(nc):
        for j in range(i, nc):
            if i + j in (4, 9):
                continue
            rank = (i * 7 + j * 2) % nv + 1
            u = np.linalg.qr(rng.normal(size=(nv, rank)))[0]
            p = Domain(u, rng.uniform(0.2, 0.8, rank))
            raw = rng.normal(size=(rank, rank))
            if i == j:
                raw = raw + raw.T
            eq.keep(eq.trial((i, j), p, np.stack([raw, raw.T])))
    return eq


def gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount():
            return
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip("requires a CUDA device")


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("budget", [0.008, 0.12, 1])
def test_projected_h_action(backend, budget):
    if backend == "gpu":
        gpu()
    eq = random_h()
    tol, cutoff = 1e-11, 0.005
    old = eq.solve(tol, 100, cutoff)
    graph = eq.links, eq.screened_links
    project = HProjection(backend, budget)
    new = eq.solve(tol, 100, cutoff, projector=project)
    assert np.allclose(old, new, rtol=1e-13, atol=1e-12)
    assert old[2] <= tol and new[2] <= tol
    assert (eq.links, eq.screened_links) == graph
    assert eq.screened_links and project.plan.edges == eq.links
    assert project.plan.workspace_bytes <= budget * 1e6
    assert (project.plan.host_staging_bytes > 0) == (backend == "gpu")
    if budget < 0.01:
        assert project.plan.batches > 10
        assert not project.plan.resident
    if budget == 1:
        assert project.plan.batches < eq.links
        assert project.plan.overlap_bytes
        assert project.plan.resident == (backend == "gpu")


@pytest.mark.parametrize("one_channel", [False, True])
def test_resident_threshold_and_mixed_ranks(one_channel):
    gpu()
    import cupy as cp

    eq = random_h()
    # Include a disconnected diagonal in the ragged table. On the
    # GPU it must receive its diagonal action, with no edge terms.
    eq.fc[5, :5] = eq.fc[:5, 5] = 0
    if one_channel:
        eq.model.parity = np.array([-1])
        for block in eq.blocks.values():
            block.rhs = block.rhs[1:]
            block.diag = block.diag[1:]
    links = eq._links(1e-4)
    assert all(target != (5, 5) for target, *_ in links)
    assert any(exchange for *_, exchange in links)
    sections = {}
    offset = 0
    for key, block in eq.blocks.items():
        sections[key] = slice(offset, offset + block.rhs.size)
        offset += block.rhs.size
    diag = np.hstack([b.diag.ravel() for b in eq.blocks.values()])
    x = np.random.default_rng(681).normal(size=len(diag))
    y = diag * x
    for target, source, f, exchange in links:
        a = eq.blocks[target]
        b = eq.blocks[source]
        s = a.domain.u.T @ b.domain.u
        z = s @ x[sections[source]].reshape(b.rhs.shape) @ s.T
        if exchange:
            z *= eq.model.parity[:, None, None]
        y[sections[target]] += f * z.ravel()
    with cp.cuda.Stream(non_blocking=True):
        resident = HProjection("gpu", 5)
        apply = resident.prepare(eq, sections, links, diag)
        assert resident.plan.resident
        first = apply(x)
        assert np.allclose(first, y, atol=1e-13, rtol=1e-13)
        assert np.allclose(apply(-x), -first, atol=1e-13, rtol=1e-13)
        assert np.array_equal(apply(x), first)
        reduced = HProjection("gpu", (resident.plan.workspace_bytes - 8) / 1e6)
        stream = reduced.prepare(eq, sections, links, diag)
        assert not reduced.plan.resident
        assert np.allclose(stream(x), y, atol=1e-13, rtol=1e-13)


def test_projected_h_guard():
    for value in [-1, 0, np.nan, None, True, np.inf]:
        with pytest.raises(ValueError, match="h_workspace_mb"):
            HProjection("cpu", value)
    with pytest.raises(ValueError, match="h_backend"):
        HProjection("other", 1)
    eq = random_h()
    with pytest.raises(MemoryError, match="h_workspace_mb"):
        eq.solve(1e-8, 1, projector=HProjection("cpu", 1e-6))
    no_links = HProjection("cpu", 0.1)
    a = eq.solve(1e-9, 0, 1.0, projector=no_links)
    assert no_links.plan.workspace_bytes == 0
    assert a[1] == 0


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("fit", ["sparse", "reference"])
def test_projected_h_ri(backend, fit):
    if backend == "gpu":
        gpu()
    case = archive.load_archive("separation")["x9.5"]
    mc = archive.reference(case)
    opts = dict(nfrozen=case["nfrozen"], preset="NormalPNO", ri_storage=fit)
    if fit == "reference":
        opts.update(t_cut_pno=0, t_cut_do=0, t_cut_mkn=0)
    host = dlpno_nevpt2(mc, **opts)
    batched = dlpno_nevpt2(mc, h_backend=backend, h_workspace_mb=1, **opts)
    assert host.h_plan is None
    assert batched.h_plan.backend == backend
    assert batched.h_plan.edges == host.fock_links["H"][0]
    assert abs(batched.norm_class["H"] - host.norm_class["H"]) < 1e-12
    assert abs(sum(batched.norm_class.values()) - batched.norm) < 1e-12
    assert abs(batched.projected["H"] - host.projected["H"]) < 1e-12
    assert batched.residuals["H"] < 1e-10
    assert abs(batched.e_corr - host.e_corr) < 1e-12
