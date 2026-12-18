"""Exercise direct and fitted nonsymmetric J/K and the GPU eigensolver."""
import numpy as np
import pytest
from pyscf import gto, scf

import electrolites
from electrolites import rohf_cis

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('spin,atom', [
    (1, 'N 0 0 0; H 0 .802 .614; H 0 -.803 .617'),
    (2, 'C 0 0 0; H 0 .96 .56; H 0 -.96 .56'),
])
def test_gpu(spin, atom, fit):
    from gpu4pyscf import scf as gpu_scf
    electrolites.enable('rohf_cis')
    mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)

    def solve(module):
        mf = module.ROHF(mol)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)

    cpu, gpu = solve(scf), solve(gpu_scf)
    assert abs(cpu.e_tot-gpu.e_tot) < 1.e-8
    # Compare on identical axes, independently of orbital signs and rotations.
    same = cpu.copy()
    same.mo_coeff, same.mo_occ = gpu.mo_coeff.get(), gpu.mo_occ.get()
    ref = rohf_cis.matrices(same, block_size=13)
    got = rohf_cis.matrices(gpu, block_size=13)
    for key in ('a', 'b'):
        assert isinstance(got[key], cp.ndarray)
        np.testing.assert_allclose(ref[key], got[key].get(), rtol=0, atol=2.e-8)
    for tda in (True, False):
        options = dict(nroots=6, tda=tda, multipoles=True, semiclassical=True, angular_points=14)
        ref = rohf_cis.analyze(cpu, **options)
        got = rohf_cis.analyze(gpu, **options)
        assert got['backend'] == 'gpu'
        assert max(got['root_residual']) < 1.e-9
        for key in ref:
            if key == 'energy' or key.startswith('f_'):
                np.testing.assert_allclose(got[key], ref[key], rtol=0, atol=2.e-7, err_msg=key)
