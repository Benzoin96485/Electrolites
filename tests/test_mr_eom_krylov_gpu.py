"""Double-precision MR-EOM amplitude response on a CUDA device."""

import json

import numpy as np
import pytest

from benchmarks import mr_eom as base
from electrolites import mr_eom
from electrolites import _mr_eom_krylov_cuda as device

cp = pytest.importorskip("cupy")
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA device required", allow_module_level=True)


@pytest.mark.parametrize("mode", ["cuda", "graph"])
@pytest.mark.parametrize("projection,alternate", [(0.0, False), (0.01, True)])
def test_device_amplitudes(projection, alternate, mode, monkeypatch):
    if mode == "graph":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA PyTorch required")
    mc = base.reference("H6", json.loads(base.DATA.read_text())["systems"]["H6"])
    roots = base.roots("H6")
    kwargs = dict(
        algebra="spatial",
        singular_pt=projection,
        tol=1e-10,
        sxd_equations="orca7" if alternate else "km",
    )
    reference = mr_eom.kernel(mc, roots, solver="newton-line", **kwargs)
    original = device.actions
    checked = set()

    def verify(step, one, two, *, xp):
        assert (xp is cp) == (mode == "cuda")
        actions = original(step, one, two, xp=xp)
        if step.name not in checked:
            x = np.random.default_rng(492).standard_normal(step.nx)
            y = xp.asarray(x)
            expected = (step.tangent(one, two), step.precondition, step.frozen)
            for action, host in zip(actions, expected, strict=True):
                got = action(y)
                np.testing.assert_allclose(
                    got if np.isscalar(got) else xp.asnumpy(got),
                    host(x),
                    atol=1e-11,
                    rtol=0,
                )
            checked.add(step.name)
        return actions

    monkeypatch.setattr(device, "actions", verify)
    solver = "newton-krylov-" + mode
    got = mr_eom.kernel(mc, roots, solver=solver, **kwargs)
    assert checked == {"T", "SXD", "U"}
    for a, b in zip(reference.steps, got.steps, strict=True):
        assert b.solver == solver
        assert len(b.linear_iterations) == len(b.linear_residuals) == b.iterations - 1
        np.testing.assert_allclose(a.one, b.one, atol=3e-9, rtol=0)
        np.testing.assert_allclose(a.two, b.two, atol=3e-9, rtol=0)
    np.testing.assert_allclose(reference.e_tot, got.e_tot, atol=1e-9, rtol=0)


def test_device_restarts():
    rng = np.random.default_rng(31)
    h = np.eye(301) + 0.015 * rng.normal(size=(301, 301))
    gpu = cp.asarray(h)
    b = rng.normal(size=len(h))
    x, steps, success = device.solve(lambda v: gpu @ v, b, 9, 1e-12, xp=cp)
    assert success and 9 < steps <= 36
    np.testing.assert_allclose(h @ x.get(), b, atol=1e-11, rtol=0)
