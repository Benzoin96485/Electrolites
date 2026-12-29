"""End-to-end SCF and magnetic transformations on a CUDA device."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites.efg_hfc import hfc
from electrolites.magnetic_pc import magnetic_operators
from electrolites.scalar_rel import scalar_relativistic


@pytest.mark.parametrize('method,reference,finite', [
    ('dkh1', 'UHF', False), ('dkh2', 'UHF', True), ('x2c', 'UHF', False),
    ('x2c', 'UKS', True), ('zora', 'UHF', False)])
def test_magnetic_device(method, reference, finite):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    from gpu4pyscf import dft as gdft
    from gpu4pyscf import scf as gscf

    mol = gto.M(atom='N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1', spin=1, unit='Bohr',
                basis='6-31g', verbose=0, nucmod=gto.mole.dyall_nuc_mod if finite else {})
    if reference == 'UHF':
        mfs = [scf.UHF(mol), gscf.UHF(mol)]
    else:
        mfs = [dft.UKS(mol, xc='pbe'), gdft.UKS(mol, xc='pbe')]
        for mf in mfs:
            mf.grids.atom_grid, mf.grids.prune = (70, 302), None
    solutions = []
    for mf in mfs:
        mf = scalar_relativistic(mf, method, grid=(110, 146))
        mf.conv_tol, mf.conv_tol_grad = 1.e-12, 2.e-8
        mf.kernel()
        assert mf.converged
        solutions.append(mf)
    cpu, gpu = solutions
    assert isinstance(gpu.make_rdm1(), cp.ndarray)
    assert cpu.with_x2c.xp is np and gpu.with_x2c.xp is cp
    assert abs(cpu.e_tot - gpu.e_tot) < 2.e-8
    orders = [1, 2] if method in ('dkh2', 'x2c') else [1]
    for order in orders:
        opts = dict(picture_change=order)
        for a, b in zip(magnetic_operators(cpu.with_x2c, 0, **opts),
                        magnetic_operators(gpu.with_x2c, 0, **opts)):
            assert isinstance(b, cp.ndarray)
            np.testing.assert_allclose(a, b.get(), atol=7.e-8, rtol=5.e-10)
        for a, b in zip(hfc(cpu, **opts), hfc(gpu, **opts)):
            for key in ('A', 'A_iso', 'A_dip', 'A_antisym', 'rho_spin'):
                np.testing.assert_allclose(a[key], b[key], atol=8.e-5, rtol=2.e-6)
