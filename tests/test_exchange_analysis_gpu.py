"""The exchange analysis on GPU4PySCF objects against PySCF and ORCA 7."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

pytest.importorskip('cupy')
from gpu4pyscf import dft as gdft, scf as gscf  # noqa: E402

from benchmarks.exchange_analysis import decomposition, network  # noqa: E402
from electrolites import exchange_analysis as ea  # noqa: E402
from electrolites import active_space  # noqa: E402
from electrolites.exchange import multicenter_exchange  # noqa: E402


@pytest.mark.parametrize('name', ['hhe_uhf', 'hfh_rohf', 'nhh_uhf'])
def test_orca_decomposition(name):
    assert max(map(abs, decomposition(name, gpu=True)['errors'].values())) < 3e-9


def test_network():
    r = network(gpu=True)
    assert r['errors']['energy'] < 2e-9 and r['errors']['contact'] < .01


@pytest.mark.parametrize('method', ['pbe', 'roks', 'df'])
def test_gpu_vs_cpu(method):
    atom, centers = 'H 0 0 0; H 0 0 2.4; H 2.35 0 1.1', [[0], [1], [2]]
    if method == 'roks':        # the ROKS of PySCF does not converge for the triangle
        atom, centers = 'H 0 0 0; He 0 0 1.5; H 0 0 3.1', [[0], [2]]
    n = len(centers)
    mol = gto.M(atom=atom, spin=n, basis='def2-svp', verbose=0)
    out = []
    for hf, ks in ((scf, dft), (gscf, gdft)):
        if method == 'df':
            mf = hf.UHF(mol).density_fit(auxbasis='def2-universal-jkfit')
        else:
            mf = (ks.ROKS if method == 'roks' else ks.UKS)(mol, xc='pbe0')
            mf.grids.level = 3
        mf.conv_tol_grad = 1e-8
        mf.run(conv_tol=1e-13)
        out.append(ea.decompose(mf, centers, [.5]*n, conv_tol=1e-12))
        if method == 'pbe' and hf is gscf:
            u = active_space.uco(mf)
            assert u['s2'] == pytest.approx(mf.spin_square()[0], abs=1e-9)
    a, b = out
    for key in a.energies:
        np.testing.assert_allclose(a.energies[key], b.energies[key], rtol=0, atol=1e-8)
    for key in ('direct', 'kinetic', 'polarization'):
        np.testing.assert_allclose(getattr(a, key), getattr(b, key), rtol=0, atol=.005)


def test_recomposition_and_stable_network():
    mol = gto.M(atom='H 0 0 0; He 0 0 1.6; H 0 0 3.2; He 0 0 4.75; H 0 0 6.3', spin=3,
                basis='6-31g', verbose=0)
    out = []
    for hf in (scf, gscf):
        mf = hf.UHF(mol)
        mf.conv_tol_grad = 1e-8
        mf.run(conv_tol=1e-13)
        centers = [[0], [2], [4]]
        r = ea.recompose(mf, centers, conv_tol=1e-12, conv_tol_grad=1e-8)
        calc = multicenter_exchange(mf, centers, [.5]*3, conv_tol=1e-12, stability=True)
        out.append((r, calc, ea.generalized_projection(calc)))
    (r, calc, gp), (r2, calc2, gp2) = out
    np.testing.assert_allclose(r.sum, r2.sum, rtol=0, atol=.002)
    np.testing.assert_allclose(r.repulsion[[0, 2]], r2.repulsion[[0, 2]], rtol=1e-6)
    np.testing.assert_allclose(gp.couplings, gp2.couplings, rtol=0, atol=.002)
    assert calc.hessian_minimum.min() > 0
    np.testing.assert_allclose(calc.hessian_minimum, calc2.hessian_minimum, rtol=0, atol=2e-3)
