"""Device contractions and paired-root controls for RHF CCSD(2)."""
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks.eom_ccsd2_h4 import AUX, SECTORS
from benchmarks.eom_ccsd2_grad_orca import water
from benchmarks.eom_degenerate import geometry
from electrolites import eom_ccsd2_grad as grad

cp = pytest.importorskip('cupy')
if not cp.is_available():
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('fitted,frozen,df_scf', [(False, [1, 6], False), (True, [0, 5], True),
                                                 (False, 1, True), (True, 1, False)])
def test_gpu_reference_and_response(fitted, frozen, df_scf):
    mol = gto.M(atom=water(0.), basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if df_scf:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf = mf.to_gpu().run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    c = mf.mo_coeff.copy()
    opts = dict(frozen=frozen, density_fit=fitted, auxbasis=AUX if fitted else None)
    for s in SECTORS:
        ref = grad.kernel(mf, s, backend='cpu', **opts)
        with (patch.object(grad, '_host', side_effect=AssertionError),
              patch('electrolites.ccsd_lambda_gpu.kernel', side_effect=AssertionError),
              patch('electrolites.dfccsd.DFCCSD.ccsd', side_effect=AssertionError)):
            result = grad.kernel(mf, s, **opts)
        assert result.backend == 'gpu'
        assert result.correlation_fitted == fitted and result.reference_fitted == df_scf
        assert result.root_residual < 1.e-8 and result.density_error < 1.e-8
        for key in ('dm1', 'gradient', 'dipole', 'reference_gradient', 'reference_dm1',
                    'relative_dipole', 'energy', 'omega'):
            assert_allclose(getattr(result, key), getattr(ref, key), atol=3.e-8, rtol=0.)
    assert bool(cp.array_equal(mf.mo_coeff, c))


def test_centroid_ammonia():
    mf = scf.RHF(geometry('nh3')).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    for sector in SECTORS:
        opts = dict(index=1, frozen=1, density_fit=True, auxbasis=AUX, group_degenerate=True)
        ref = grad.kernel(mf, sector, backend='cpu', **opts)
        r = grad.kernel(mf, sector, **opts)
        assert r.indices == ref.indices == (1, 2)
        assert r.gap > 1.e-3 and np.isfinite(r.conditioning)
        assert_allclose(r.dm1, ref.dm1, atol=1.e-8, rtol=0.)
        assert_allclose(r.gradient, ref.gradient, atol=1.e-8, rtol=0.)
