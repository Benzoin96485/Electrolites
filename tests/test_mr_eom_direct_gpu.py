"""Optional CUDA checks for the spin-projected CI operator and solve."""

import json

import numpy as np
import pytest

from benchmarks import mr_eom_spatial as spatial
from electrolites import mr_eom
from electrolites import _mr_eom_direct_cuda as cuda
from electrolites._mr_eom_direct import PairHamiltonian

cp = pytest.importorskip("cupy")
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
pytestmark = pytest.mark.skipif(not devices, reason="requires CUDA")


@pytest.mark.parametrize(
    "n,nc,no,na,nb",
    [(5, 0, 2, 1, 0), (6, 1, 4, 3, 2), (7, 2, 5, 3, 3), (35, 1, 3, 2, 2)],
)
def test_device_action(n, nc, no, na, nb, monkeypatch):
    rng = np.random.default_rng(1502)
    h = rng.normal(size=(n, n))
    eri = rng.normal(size=(n,) * 4)
    d, _, u, _ = mr_eom.project(
        n, nc, no, na, nb, mr_eom._CLASSES["T"], 500, direct_roots=2
    )
    op = PairHamiltonian(d, nc, no, h, eri)
    act = cuda._Action(op, u)
    for width in (1, 4, 3):
        x = np.asfortranarray(rng.normal(size=(u.shape[1], width)))
        ref = u.T @ op.apply(u @ x)
        np.testing.assert_allclose(act(cp.asarray(x)).get(), ref, atol=1e-11, rtol=0)
    monkeypatch.setattr(cuda, "_budget", lambda *args: 10**14)
    with pytest.raises(MemoryError, match="CUDA arrays"):
        cuda.solve(op, u, np.ones(u.shape[1]), 1, 1e-8, 50)


@pytest.mark.parametrize("name", ["H7_def2-SVP", "CH2O_STO-3G"])
def test_host_residual_and_spectrum(name):
    mc = spatial.reference(name, json.loads(spatial.DATA.read_text())["systems"][name])
    roots = spatial.roots(name.split("_")[0])
    out = spatial.solve(name, mc, "CCPT", ci_solver="direct-cuda", ci_tol=1e-10)
    dense = out.diagonalize(roots, ci_solver="dense")
    np.testing.assert_allclose(out.e_tot, dense.e_tot, rtol=0, atol=1e-10)
    for s in roots:
        assert np.max(out.ci_info[s].residuals) < 1e-10
    for x, y in zip(out.states, dense.states, strict=True):
        assert abs(x.coefficients @ y.coefficients) == pytest.approx(1, abs=1e-8)
    np.testing.assert_allclose(
        mr_eom.properties(out).oscillator_strength,
        mr_eom.properties(dense).oscillator_strength,
        atol=1e-8,
        rtol=0,
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        out.diagonalize(roots, ci_max_cycle=1)
