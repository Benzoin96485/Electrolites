"""Independent CPU and A100 SCF solutions and both odd-response orders."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import dkh_hfc
from electrolites.scalar_rel import scalar_relativistic


@pytest.mark.parametrize('method,xc,finite', [
    ('dkh1', None, False), ('dkh2', None, True),
    ('dkh2', 'pbe', False), ('dkh2', 'pbe0', True), ('dkh2', 'camb3lyp', False)])
def test_device(method, xc, finite):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf import dft as gdft
    from gpu4pyscf import scf as gscf

    mol = gto.M(atom='N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1', spin=1, unit='Bohr',
                basis='6-31g', verbose=0, nucmod=gto.mole.dyall_nuc_mod if finite else {})
    results = []
    for hf, ks, xp in ((scf, dft, np), (gscf, gdft, cp)):
        mf = hf.UHF(mol) if xc is None else ks.UKS(mol, xc=xc)
        if xc:
            mf.grids.atom_grid, mf.grids.prune = (75, 302), None
            mf.small_rho_cutoff = 0
        mf = scalar_relativistic(mf, method).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        ops = dkh_hfc.operators(mf.with_x2c, 0)
        for name in ('soc', 'noc', 'spin', 'mixed'):
            assert isinstance(ops[name], xp.ndarray)
        a = dkh_hfc.analyze(mf, [0, 2])
        b = dkh_hfc.analyze(mf, [0, 2], response='nucorb')
        assert a['backend'] == ('cpu' if xp is np else 'gpu')
        assert a['response_residual'] < 1.e-8 and b['response_residual'] < 1.e-8
        np.testing.assert_allclose(a['A_orb'], b['A_orb'], atol=2.e-6, rtol=0.)
        results.append((float(mf.e_tot), ops, a))
    (e, o, c), (eg, og, g) = results
    assert abs(e-eg) < 1.e-8
    for key in ('soc', 'noc', 'spin', 'mixed'):
        np.testing.assert_allclose(o[key], og[key].get(), rtol=2.e-9, atol=2.e-8)
    for key in ('A_orb', 'A_spin', 'A_mixed', 'A_model'):
        np.testing.assert_allclose(c[key], g[key], rtol=1.e-6, atol=3.e-5)
