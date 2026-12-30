"""Converged device reaction field, shielding and orbital sum controls."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import nmr, td_point_potential
from electrolites.ncs import ncs

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('requires a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin, xc, point', [
    (0, None, False), (1, 'camb3lyp', True), (1, 'tpss', False), (0, 'tpssh', True)])
def test_shielding_and_ownership(spin, xc, point):
    mol = gto.M(atom='O .11 .13 -.08; H 0 .71 .57; H .24 -.82 .41',
                basis='6-31g', charge=spin, spin=spin, verbose=0)
    if xc:
        base = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        base.grids.atom_grid, base.grids.prune = (50, 194), None
    else:
        base = scf.RHF(mol)

    def attach(mf):
        if point:
            return td_point_potential.attach(mf, eps=11., lebedev_order=11)
        obj = mf.PCM()
        obj.with_solvent.set(eps=11., lebedev_order=11)
        return obj

    cpu, gpu = attach(base), attach(base.to_gpu())
    cpu.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    gpu.run(cp.asarray(cpu.make_rdm1()), conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    assert cpu.converged and gpu.converged
    sites = np.vstack((mol.atom_coords(), [[1.5, 2., -.7]]))
    ref = nmr.shielding(cpu, points=sites)
    q = gpu.with_solvent._intermediates['q_sym'].copy()
    got = nmr.shielding(gpu, points=sites)
    assert got['backend'] == 'gpu' and got['orbital_gradient'] < 1.e-6
    for key in ('dia', 'para', 'total'):
        np.testing.assert_allclose(got[key], ref[key], atol=1.e-4, rtol=0.)
    natural = ncs(gpu, points=sites)
    np.testing.assert_allclose(natural.total, got['total'], atol=1.e-7, rtol=0.)
    orbitals = nmr.orbital_shielding(gpu, points=sites, origin=[3., 2., 1.])
    total = orbitals['total'].sum(axis=-3)
    if spin:
        total = total.sum(axis=0)
    np.testing.assert_allclose(total, got['total'], atol=1.e-7, rtol=0.)
    cp.testing.assert_array_equal(gpu.with_solvent._intermediates['q_sym'], q)

    left = nmr.spin_spin(cpu, [(0, 1), (2, 1)])
    right = nmr.spin_spin(gpu, [(0, 1), (2, 1)], max_rhs=2)
    assert right['backend'] == 'gpu' and right['residual'] < 1.e-8
    for name, value in right['K'].items():
        np.testing.assert_allclose(value, left['K'][name], atol=2.e-5, rtol=1.e-6)
    cp.testing.assert_array_equal(gpu.with_solvent._intermediates['q_sym'], q)
