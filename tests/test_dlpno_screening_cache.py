"""The AO-pair screen must follow the primary molecule across calls."""
import numpy as np
import pytest
from pyscf import df, gto

pytest.importorskip("cupy")
from electrolites.dlpno import dfints  # noqa: E402


def test_geometry_and_basis():
    def evaluate(z, basis, split=False):
        mol = gto.M(atom=f'H 0 0 {-z}; H 0 0 {z}', basis=basis, verbose=0)
        aux = df.addons.make_auxmol(mol, 'def2-svp-ri')
        groups = [[0], [1]] if split else [[0, 1]]
        actual = np.concatenate([dfints.aux_e2_atoms(mol, aux, g).get() for g in groups], axis=2)
        expected = df.incore.aux_e2(mol, aux, aosym='s1')
        err = np.max(abs(actual-expected))
        print(f'H2 at {2*z} A  max |GPU - libcint| = {err:.3g}  entries = {len(dfints._QCOND)}')
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.)
        return actual

    dfints._QCOND.clear()
    try:
        evaluate(28., 'def2-svp')
        a = evaluate(.36, 'def2-svp', split=True)
        assert len(dfints._QCOND) == 2
        assert abs(a[0, a.shape[0]//2, 0]) > .5
        np.testing.assert_allclose(evaluate(.36, 'def2-svp'), a, atol=1e-11, rtol=0.)
        assert len(dfints._QCOND) == 2
        # Same shell layout, different primitive exponents.
        evaluate(3., {'H': [[0, (10., 1.)]]})
        evaluate(3., {'H': [[0, (.12, 1.)]]})
        assert len(dfints._QCOND) == 4
    finally:
        dfints._QCOND.clear()


if __name__ == '__main__':
    test_geometry_and_basis()
