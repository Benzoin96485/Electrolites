"""Dense and streamed MP5 blocks must give identical energies and response."""

import numpy as np
import pytest
from pyscf import scf

from electrolites import mp5
from test_mp5 import _reference


@pytest.mark.parametrize(
    "name,frozen,aux,width",
    [
        ("h2o", 0, None, 3),
        ("nh2", 1, None, 2),
        ("lih", 0, "cc-pvdz-ri", 1),
        ("ch2", 1, "cc-pvdz-ri", 3),
    ],
)
def test_tiles(name, frozen, aux, width):
    mf = _reference(name)
    opts = dict(frozen=frozen, auxbasis=aux, gradient=True)
    full = mp5.kernel(mf, **opts)
    tiled = mp5.kernel(mf, **opts, vvvv_block=width)
    assert full.vvvv_block is None and tiled.vvvv_block == width
    assert tiled.estimated_bytes == mp5.memory(mf, **opts, vvvv_block=width)
    assert full.estimated_bytes == mp5.memory(mf, **opts)
    assert tiled.parts == pytest.approx(full.parts, abs=2e-13, rel=0.0)
    assert abs(tiled.e_corr - tiled.e_density) < 2e-13
    for key in ("de", "dipole", "dm1"):
        np.testing.assert_allclose(getattr(tiled, key), getattr(full, key), atol=1e-11, rtol=0.0)


def test_budget():
    mf = _reference("h2", basis="cc-pvdz")
    full = mp5.memory(mf)
    assert full == mp5.memory(scf.RHF(mf.mol))
    floor = mp5.memory(mf, vvvv_block=1)
    assert floor < full
    budget = (floor + full) / 2
    tiled = mp5.kernel(mf, max_memory=budget / 1e6)
    assert 1 <= tiled.vvvv_block < mf.mol.nao - 1
    assert tiled.estimated_bytes <= budget
    assert tiled.parts == pytest.approx(mp5.kernel(mf).parts, abs=2e-13, rel=0.0)
    with pytest.raises(MemoryError, match="estimate"):
        mp5.kernel(mf, max_memory=(floor - 10) / 1e6)
    for bad in (True, -1, 0, 1.5):
        with pytest.raises(ValueError, match="vvvv"):
            mp5.kernel(mf, vvvv_block=bad)


def test_bounded_intermediates():
    """Force secondary cuts through both sides of a Q–Q diagram."""
    from electrolites._mp5_tensor import _scalar
    from electrolites._mp5_terms import terms

    row = next(t for t in terms("qq", True) if t.indices[1:] == ("ijcd", "klab", "mjbd", "klec"))
    rng = np.random.default_rng(12)
    x = [rng.normal(size=(3,) * 4) for _ in row.blocks]
    reference = [np.zeros_like(a) for a in x]
    exact = _scalar(np, row, x.copy(), reference, True, 81)
    cut = [np.zeros_like(a) for a in x]
    energy = _scalar(np, row, x.copy(), cut, True, 9)
    assert abs(energy - exact) < 1e-10
    np.testing.assert_allclose(cut, reference, rtol=1e-13, atol=2e-12)
