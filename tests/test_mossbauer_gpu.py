"""GPU contact, EFG and hyperfine tests with compact and tight core basis functions."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import mossbauer as mb
from electrolites.scalar_rel import scalar_relativistic

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def test_gpu_cp_ppp_and_hyperfine():
    from gpu4pyscf import scf as gscf
    # Direct J/K SCFs from independent HF implementations, high-spin Fe(III).
    mol = gto.M(atom='Fe 0 0 0', basis=mb.romelt_basis(), charge=3, spin=5, verbose=0)
    a = scf.UHF(mol).run(conv_tol=1.e-11)
    b = gscf.UHF(mol).run(conv_tol=1.e-11)
    assert a.converged and b.converged
    x, y = [mb.analyze(mf, spin=[0, 0, 2.5])[0] for mf in (a, b)]
    assert x['protocol'] == y['protocol']
    assert x['rho0'] == pytest.approx(y['rho0'], abs=1.e-5)
    np.testing.assert_allclose(x['hfc']['A'], y['hfc']['A'], atol=3.e-5)
    np.testing.assert_allclose(x['field_t'], y['field_t'], atol=5.e-5)
    np.testing.assert_allclose(x['V'], y['V'], atol=1.e-6)


@pytest.mark.parametrize('method', [None, 'nr', 'dkh2', 'x2c'])
def test_gpu_molecular_density(method):
    from gpu4pyscf import scf as gscf
    mol = gto.M(atom='Fe 0 .1 0; F 0 0 1.75; F .4 -.2 -1.76', charge=1,
                spin=5, basis='def2-svp', nucmod={} if method is None else gto.mole.dyall_nuc_mod,
                verbose=0)
    d = scf.UHF(mol).get_init_guess(key='atom')
    a, b = scf.UHF(mol), gscf.UHF(mol)
    if method is not None:
        a, b = [scalar_relativistic(z, method) for z in (a, b)]
    x, y = [mb.analyze(mf, dm=data)[0] for mf, data in ((a, d), (b, cp.asarray(d)))]
    assert x['protocol'] == y['protocol']
    assert x['rho0'] == pytest.approx(y['rho0'], abs=2.e-5)
    np.testing.assert_allclose(x['V'], y['V'], atol=8.e-7)
    assert x['dEQ_mm_s'] == pytest.approx(y['dEQ_mm_s'], abs=2.e-6)
    np.testing.assert_allclose(mb.lines(cp.asarray(x['V']))['velocity_mm_s'],
                               mb.lines(y, shift_mm_s=0.)['velocity_mm_s'], atol=2.e-6)


@pytest.mark.parametrize('basis', ['CP(PPP)', 'TZVP'])
def test_gpu_water_transfer(basis):
    from pyscf import dft

    mol = gto.M(atom='Fe 0 0 0; F .1 .2 1.79', basis=mb.romelt_basis(fe_basis=basis),
                charge=2, spin=5, verbose=0)
    cal = mb.romelt(fe_basis=basis)
    initial = dft.UKS(mol, xc='B3LYP5').get_init_guess()
    pair = []
    for gpu in (False, True):
        mf = dft.UKS(mol, xc='B3LYP5')
        mf = mb.romelt_water(mf.to_gpu() if gpu else mf)
        mf = mb.configure_grid(mf, radial=120, angular=302, ligand_level=2)
        mf.conv_tol, mf.conv_tol_grad = 1.e-10, 1.e-6
        mf.kernel(dm0=initial)
        assert mf.converged
        row, = mb.analyze(mf, geometry='TPSS', calibration=cal, extrapolate='allow')
        assert row['protocol'] == cal.protocol
        pair.append(row)
    a, b = pair
    for key in ('rho0', 'V', 'isomer_shift_mm_s', 'dEQ_mm_s'):
        np.testing.assert_allclose(a[key], b[key], atol=2.e-5, rtol=0, err_msg=key)
