"""Public UHF, density-fitted UHF and UKS exchange calculations on one GPU."""
import numpy as np
import pytest
from pyscf import gto, dft, scf

pytest.importorskip('cupy')
from gpu4pyscf import dft as gdft, scf as gscf  # noqa: E402

from benchmarks.multicenter_exchange import run  # noqa: E402
from electrolites import broken_symmetry as bs  # noqa: E402


@pytest.mark.parametrize('name', ['h3', 'li3', 'h4'])
def test_orca_spin_flips(name):
    result = run(name, gpu=True)
    errors = result['errors']
    assert errors['energy'] < 1e-8 and errors['coupling'] < .001
    assert max(errors['spin_square'], errors['population']) < 5e-6


@pytest.mark.parametrize('method', ['pbe', 'df'])
def test_gpu_vs_cpu_hydrogen_triangle(method):
    mol = gto.M(atom='H 0 0 0; H 0 0 2.4; H 2.35 0 1.1', spin=3, basis='def2-svp', verbose=0)
    results = []
    for hf, ks in ((scf, dft), (gscf, gdft)):
        if method == 'pbe':
            mf = ks.UKS(mol, xc='pbe')
            mf.grids.level = 3
        else:
            mf = hf.UHF(mol).density_fit(auxbasis='def2-universal-jkfit')
        mf.conv_tol_grad = 1e-8
        mf.run(conv_tol=1e-13)
        energy = float(mf.e_tot)
        calc = bs.multicenter_exchange(mf, [[0], [1], [2]], [.5]*3,
                                       conv_tol=1e-13, min_spin=.5)
        results.append(calc)
        assert mf.mol.spin == 3 and float(mf.e_tot) == energy
        assert (mf.grids if method == 'pbe' else mf.with_df).mol is mol
    a, b = results
    np.testing.assert_allclose(a.fit.energies, b.fit.energies, rtol=0, atol=1e-8)
    np.testing.assert_allclose(a.fit.couplings, b.fit.couplings, rtol=0, atol=.002)
    np.testing.assert_allclose(a.spin_populations, b.spin_populations, rtol=0, atol=3e-6)
