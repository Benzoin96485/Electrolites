"""Real A100 parity for native RI projected IP and EA."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc.dfccsd import DFCCSD

from electrolites import local_eom as le, local_eom_ri as ri
import test_local_eom_gpu

mf = test_local_eom_gpu.mf


@pytest.fixture(scope='module')
def refs(mf):
    from electrolites.dfccsd import DFCCSD as DeviceDF
    host = DFCCSD(mf, frozen=1)
    host.with_df.auxbasis = 'def2-svp-ri'
    gpu = DeviceDF(mf.to_gpu(), frozen=1, auxbasis='def2-svp-ri')
    for c in (host, gpu):
        c.conv_tol, c.conv_tol_normt = 1e-12, 1e-10
        c.kernel()
        assert c.converged
    return host, gpu


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_ri_device(refs, sector):
    host, gpu = refs
    canonical = le.Problem(host, sector)
    sel = le.pno_space(host, sector, cutoff=1e-4)
    x = np.random.default_rng(191).normal(size=(3, sel.size))
    target = canonical.solve(sel, 2, dyson=True)
    for ref, tol in ((host, 5e-12), (gpu, 2e-8)):
        p = ri.Problem(ref, sector, backend='gpu', tile=7).prepare(sel)
        assert hasattr(p._op.data[0], '__cuda_array_interface__')
        for left in (False, True):
            y = p.action(sel, x, left=left)
            z = canonical.action(sel, x, left=left)
            print(sector, 'device RI', left, 'max action error', abs(y-z).max())
            assert_allclose(y, z, rtol=0, atol=tol)
        roots = p.solve(sel, 2, method='davidson', dyson=True)
        print('energy error', max(abs(roots.energies-target.energies)), 'residue error',
              max(abs(roots.dyson.residue-target.dyson.residue)))
        assert_allclose(roots.energies, target.energies, rtol=0, atol=2e-8)
        assert_allclose(roots.dyson.residue, target.dyson.residue, rtol=0, atol=2e-8)
        assert_allclose(roots.full_residual, target.full_residual, rtol=0, atol=2e-8)
        compact = p.solve_local(sel, 2, method='davidson', check_full=True)
        assert_allclose(compact.full_residual, roots.full_residual, rtol=0, atol=2e-9)
        assert_allclose(compact.energies, roots.energies, rtol=0, atol=2e-9)
