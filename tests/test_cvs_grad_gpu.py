"""Device regressions in addition to python -m benchmarks.cvs_grad --gpu.

Run PYTHONPATH=. python tests/test_cvs_grad_gpu.py on one GPU.
"""

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

from benchmarks import cvs_grad as dense
from electrolites import cvs_grad


def all_holes(name):
    """In the unprojected limit compare existing valence implementations."""
    mc, _ = dense.reference(name, gpu=True)
    u = not np.isscalar(mc.nocc)
    core = ({s: range(n) for s, n in zip(('alpha', 'beta'), mc.nocc)} if u else range(mc.nocc))
    for sector in ('EE', 'IP'):
        fn = mc.eomee_grad if sector == 'EE' else mc.ipccsd_grad
        opts = {'spin': 'alpha'} if sector == 'IP' and u else {}
        valence = fn(nroots=2, **opts)
        before = mc.l1, mc.l2, getattr(mc, '_grad_ecorr', None)
        if u:
            ovov = mc.ao2mo().ovov
        full = fn(core=core, nroots=1, relative=False, **opts)
        assert (mc.l1, mc.l2, getattr(mc, '_grad_ecorr', None)) == before
        if u:
            assert mc.ao2mo().ovov is ovov
        assert full.outside_norm < 1e-10
        print(name, sector, 'unprojected max gradient error',
              abs(full.gradient - valence.gradient).max(), flush=True)
        assert_allclose(full.energy, valence.energy, atol=1e-8, rtol=0)
        assert_allclose(full.gradient, valence.gradient, atol=2e-8, rtol=0)
        assert_allclose(full.dm1, valence.dm1, atol=2e-8, rtol=0)


def scan(sector):
    def mol(z):
        return gto.M(atom=f'Li 0 0 0; H 0 0 {z}; Li 15 0 0; H 15 0 1.55',
                     basis='sto-3g', verbose=0)

    mf = scf.RHF(mol(1.50)).to_gpu().set(conv_tol=1e-12)
    scanner = cvs_grad.Scanner(mf, [0, 1], sector, nroots=2, relative=False, auxbasis=dense.AUX)
    for i, z in enumerate((1.50, 1.60)):
        scanner(mol(z))
        result = scanner.result
        print(sector, z, result.selection, result.core_overlap, flush=True)
        assert scanner.converged and result.index == i
        if i:
            assert result.core_overlap > .999 and result.selection.scores[1] > .998


if __name__ == '__main__':
    for case in ('water_df', 'nh2_df'):
        all_holes(case)
    for kind in ('EE', 'IP'):
        scan(kind)
