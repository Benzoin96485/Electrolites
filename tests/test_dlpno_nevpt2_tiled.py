"""Spin-complete class H in bounded work arrays."""

import numpy as np
import pytest

from benchmarks import dlpno_nevpt2_presets as archive
from electrolites._nevpt2_h_tiled import contract_h, plan_h
from electrolites.dlpno_nevpt2 import canonical_ri_limit


def require_gpu():
    cupy = pytest.importorskip("cupy")
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip("needs a CUDA device")


def check_tiles(shape, mb, backend):
    nc, nv, p = shape
    rng = np.random.default_rng(591)
    core = -rng.uniform(0.2, 1.4, nc)
    virtual = rng.uniform(0.01, 3.0, nv)
    # Slicing out the actives makes the same non-contiguous host view
    # seen in a real calculation.
    factors = rng.normal(scale=0.1, size=(nc, nv + 3, p))[:, 3:]
    k = np.einsum("iaP,jbP->ijab", factors, factors)
    d = (
        virtual[None, None, :, None]
        + virtual[None, None, None, :]
        - core[:, None, None, None]
        - core[None, :, None, None]
    )
    weight = k * (2 * k - k.swapaxes(2, 3))
    want = -np.sum(weight / d), np.sum(weight / d**2)
    plan = plan_h(nc, nv, p, backend, mb)
    assert plan.workspace_bytes <= mb * 1e6
    e, norm2, r2 = contract_h(factors, core, virtual, plan)
    assert np.allclose((e, norm2), want, atol=1e-13, rtol=1e-13)
    assert r2 < 1e-26
    return plan


@pytest.mark.parametrize(
    "shape", [(1, 1, 3), (7, 1, 9), (1, 5, 7), (5, 8, 11), (3, 7, 29)]
)
@pytest.mark.parametrize("mb", [0.00021, 0.001, 0.02, 1.0])
def test_tiled_h_ordered_spin_sum(shape, mb):
    plan = check_tiles(shape, mb, "cpu")
    if mb < 0.0003:
        assert plan.auxiliary == plan.holes == plan.virtuals == 1
    if mb == 1:
        assert plan.tiles == 1


def test_gpu_h_ordered_spin_sum():
    require_gpu()
    import cupy as cp

    for mb in (0.002, 0.02, 1.0):
        check_tiles((4, 7, 39), mb, "gpu")
    with cp.cuda.Stream(non_blocking=True):
        check_tiles((5, 9, 71), 0.005, "gpu")


@pytest.mark.parametrize("label", ["NH2", "NH3-3", "N2-6"])
@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_tiled_h_rijk(label, backend):
    if backend == "gpu":
        require_gpu()
    case = archive.load_archive("rijk")[label]
    mc = archive.reference(case)
    kwargs = {"nfrozen": case["nfrozen"]}
    expected = canonical_ri_limit(mc, **kwargs)
    result = canonical_ri_limit(mc, **kwargs, h_backend=backend, h_workspace_mb=0.05)
    assert result.h_plan.tiles > 1 and expected.h_plan is None
    assert result.h_plan.workspace_bytes <= 50000
    assert result.ri_entries == expected.ri_entries
    assert abs(expected.norm - result.norm) < 1e-11
    assert abs(expected.e_corr - result.e_corr) < 1e-11
    assert abs(result.e_corr - case["results"]["FIC"]["e2"]) < 1e-10
    for k in "ABCDEFGH":
        assert result.residuals[k] < 1e-13
        assert abs(result.e_class[k] - expected.e_class[k]) < 1e-11


def test_h_plan_guards():
    with pytest.raises(ValueError, match="h_backend"):
        plan_h(1, 2, 3, "none", 1.0)
    with pytest.raises(MemoryError, match="h_workspace_mb"):
        plan_h(1, 2, 3, "cpu", 1e-6)
    for mb in [0, -1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="h_workspace_mb"):
            plan_h(1, 2, 3, "cpu", mb)
    plan = plan_h(2, 1, 3, "cpu", 0.1)
    with pytest.raises(ValueError, match="denominator"):
        contract_h(np.ones((2, 1, 3)), np.array([-0.1, 0.2]), np.array([0.1]), plan)
    with pytest.raises(ArithmeticError, match="nonfinite"):
        contract_h(
            np.full((2, 1, 3), np.nan), np.array([-1.0, -0.1]), np.array([1.0]), plan
        )
    for shape in [(2, 0, 3), (0, 3, 4)]:
        nc, nv, _ = shape
        empty = plan_h(*shape, "cpu", 1.0)
        assert not empty.tiles and empty.workspace_bytes == 0
        assert contract_h(np.empty(shape), np.zeros(nc), np.zeros(nv), empty) == (
            0.0,
            0.0,
            0.0,
        )
