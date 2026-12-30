"""Compare nuclear responses on independently converged CPU and GPU orbitals."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import dkh_hfc
from electrolites.scalar_rel import scalar_relativistic


@pytest.fixture(scope="module", autouse=True)
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')


@pytest.mark.parametrize('method,order,xc,finite', [
    ('dkh1', 1, None, False), ('dkh2', 1, None, True),
    ('dkh2', 2, None, False), ('dkh2', 2, 'pbe', True),
    ('dkh2', 2, 'pbe0', False), ('dkh2', 2, 'camb3lyp', True)])
def test_device_grad(method, order, xc, finite):
    from gpu4pyscf import dft as gdft
    from gpu4pyscf import scf as gscf

    mol = gto.M(atom='N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1', spin=1, unit='Bohr',
                basis='6-31g', verbose=0, nucmod=gto.mole.dyall_nuc_mod if finite else {})
    axes = np.array([[[.1, -.2, .6], [-.1, .1, .3], [.6, -.4, -.15]],
                     [[-.7, .4, .6], [.2, .8, .3], [.1, -.2, -.45]]])
    results = []
    for hf, ks, backend in ((scf, dft, 'cpu'), (gscf, gdft, 'gpu')):
        mf = hf.UHF(mol) if xc is None else ks.UKS(mol, xc=xc)
        if xc:
            mf.grids.atom_grid, mf.grids.prune = (75, 302), None
            mf.small_rho_cutoff = 0
        mf = scalar_relativistic(mf, method).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        assert mf.converged
        a = dkh_hfc.gradients(mf, [0, 2], picture_change=order, directions=axes, conv_tol=1.e-11)
        assert a['backend'] == backend and a['picture_change'] == order
        assert max(a['nuclear_residual'], a['response_residual']) < 1.e-8
        results.append((float(mf.e_tot), a))
    (e, c), (eg, g) = results
    assert abs(e-eg) < 1.e-8
    for key in ('dA_orb', 'dA_spin', 'dA_mixed', 'dA_model'):
        tol = 5.e-6 if key in ('dA_orb', 'dA_mixed') else 5.e-5
        np.testing.assert_allclose(c[key], g[key], atol=tol, rtol=2.e-6)


@pytest.mark.parametrize('solvent,xc', [('gaussian', 'HF'), ('point', 'pbe0')])
def test_solvated_device(solvent, xc):
    from benchmarks import dkh_hfc_grad as bench

    result = []
    for gpu in (False, True):
        mf = bench.solve(solvent=solvent, xc=xc, gpu=gpu)
        a = dkh_hfc.gradients(mf, [0, 2], directions=bench.sc.ref.DIRECTION,
                              conv_tol=1.e-11)
        assert a['solvent']['solute_potential'] == solvent
        assert a['backend'] == ('gpu' if gpu else 'cpu')
        assert max(a['nuclear_residual'], a['response_residual']) < 1.e-8
        result.append((float(mf.e_tot), a))
    (e, c), (eg, g) = result
    assert abs(e-eg) < 1.e-8
    for key in ('dA_spin', 'dA_mixed', 'dA_orb', 'dA_model'):
        np.testing.assert_allclose(c[key], g[key], atol=5.e-6, rtol=1.e-6)
