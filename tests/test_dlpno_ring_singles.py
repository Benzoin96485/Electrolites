"""Compare factored open-shell CC ring terms with the direct spin-orbital sums."""
import numpy as np
import pytest

from electrolites.dlpno.ref_uhf2 import _ring_singles


@pytest.mark.parametrize('naux, nocc, nv', [(1, 2, 1), (13, 4, 7), (31, 5, 16)])
def test_projected_ring_singles(naux, nocc, nv):
    rng = np.random.default_rng(701)
    # Preserve the strides of the occupied and virtual slices and avoid
    # relying on symmetry between the two virtual indices.
    tensor = rng.normal(size=(naux, nocc+nv, nocc+nv))
    k = tensor[:, 1, nocc:]
    vv = tensor[:, nocc:, nocc:]
    t = rng.normal(size=nv)
    expected = (np.einsum('Qc,Qbd,d->bc', k, vv, t)
                - np.einsum('Qd,d,Qbc->bc', k, t, vv))
    np.testing.assert_allclose(_ring_singles(k, vv, t), expected, rtol=1e-13, atol=2e-13)
