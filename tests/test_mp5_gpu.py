"""Exercise all MP5 contraction paths on a CUDA device."""

import numpy as np
import pytest

from electrolites import mp5
from test_mp5 import _reference

cp = pytest.importorskip("cupy")


def _device():
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        return False


pytestmark = pytest.mark.skipif(not _device(), reason="requires a CUDA device")


def _compare(a, b):
    assert (a.backend, b.backend) == ("cpu", "gpu")
    assert a.converged and b.converged
    assert a.increments == pytest.approx(b.increments, abs=2e-12, rel=0.0)
    assert abs(b.e_density - b.e_corr) < 2e-11
    for k in ("dm1", "dipole", "de"):
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), rtol=0.0, atol=2e-10)


@pytest.mark.parametrize(
    "name,frozen,aux",
    [
        ("h2o", 1, None),
        ("nh2", 0, None),
        ("ch2", 1, "cc-pvdz-ri"),
        ("lih", 0, "cc-pvdz-ri"),
    ],
)
def test_cuda(name, frozen, aux):
    mf = _reference(name)
    opts = dict(frozen=frozen, auxbasis=aux)
    a = mp5.kernel(mf, gradient=True, **opts)
    b = mp5.kernel(mf, gradient=True, backend="gpu", **opts)
    _compare(a, b)
    c = mp5.kernel(mf, backend="gpu", **opts)
    assert c.backend == "gpu" and abs(a.e_corr - c.e_corr) < 2e-12


@pytest.mark.parametrize("name", ["h2o", "nh2"])
def test_gpu_reference(name):
    pytest.importorskip("gpu4pyscf")
    mf = _reference(name)
    opts = dict(frozen=1, gradient=True)
    mg = mf.to_gpu()
    a = mp5.kernel(mf, **opts)
    b = mp5.kernel(mg, **opts)
    _compare(a, b)
    assert hasattr(mg.mo_coeff[0], "__cuda_array_interface__")


@pytest.mark.parametrize("name,aux", [("nh2", None), ("lih", "cc-pvdz-ri")])
def test_tiled_cuda(name, aux):
    mf = _reference(name)
    a = mp5.kernel(mf, auxbasis=aux, gradient=True)
    b = mp5.kernel(mf, auxbasis=aux, gradient=True, backend="gpu", vvvv_block=2)
    assert b.vvvv_block == 2
    _compare(a, b)
