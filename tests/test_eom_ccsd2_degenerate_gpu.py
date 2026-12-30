"""Independent physical subspaces and analytic derivative blocks on A100."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

from benchmarks import eom_ccsd2_degenerate as bench
from benchmarks.eom_ccsd2_grad import FIELD, direction, perturbation
from benchmarks.eom_degenerate import geometry
from electrolites import eom_ccsd2_degenerate as deg

cp = pytest.importorskip('cupy')
if not cp.is_available():
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name,fitted', [('nh3', True), ('ch4', False)])
def test_device_subspaces(name, fitted):
    mf = scf.RHF(geometry(name)).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    for sector, indices in bench.CASES[name].items():
        opts = dict(frozen=1, density_fit=fitted, auxbasis=bench.AUX if fitted else None)
        a = deg.kernel(mf, indices, sector, backend='cpu', **opts)
        b = deg.kernel(mf.to_gpu(), indices, sector, basis=bench.mix(len(indices)), **opts)
        assert b.centroid.backend == 'gpu'
        assert b.block_residual < 1.e-8
        s = a.left @ b.right.T
        assert_allclose(b.right, s.T @ a.right, atol=3.e-8, rtol=0.)
        assert_allclose(a.left, s @ b.left, atol=3.e-8, rtol=0.)
        for attr in ('dm1_matrix', 'gradient_matrix', 'dipole_matrix'):
            expected = np.einsum('ia,ab...,bj->ij...', np.linalg.inv(s), getattr(a, attr), s)
            assert_allclose(getattr(b, attr), expected, atol=3.e-8, rtol=0.)
        kw = dict(direction=direction(mf.mol), field=FIELD, potential=.1*perturbation(mf.mol))
        assert_allclose(a.slopes(**kw), b.slopes(**kw), atol=2.e-8, rtol=0.)
