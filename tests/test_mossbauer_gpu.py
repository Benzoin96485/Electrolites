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


def test_aqueous_calibrated_cartesian_response():
    from pyscf import dft

    mol = gto.M(atom='Fe .1 -.05 .2; F .25 .12 1.96', basis=mb.romelt_basis(fe_basis='TZVP'),
                charge=2, spin=5, verbose=0)
    mf = mb.configure_grid(mb.romelt_water(dft.UKS(mol, xc='B3LYP5')),
                           radial=90, angular=194, ligand_level=1)
    mf.with_solvent.lebedev_order = 11
    mf.small_rho_cutoff = 0.
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
    assert mf.converged
    cal = mb.romelt(fe_basis='TZVP')
    opts = dict(geometry='TPSS', calibration=cal, spin=[.5, -.1, .7], extrapolate='allow')
    device = mf.to_gpu()
    a, = mb.gradients(mf, **opts)
    b, = mb.gradients(device, **opts)
    assert b['backend'] == 'gpu' and b['solvent'] == a['solvent']
    assert b['solvent']['equilibrium'] and b['grid_response']
    assert b['protocol'] == cal.protocol and b['response_residual'] < 1.e-8
    assert not device.with_solvent.equilibrium_solvation
    assert b['splitting_status'] == a['splitting_status'] == 'regular'
    for key in ['drho0', 'dV', 'd_isomer_shift_mm_s', 'd_dEQ_mm_s', 'd_abs_dEQ_mm_s',
                'dA', 'd_field_t']:
        tol = 2.e-5 if key in ('dA', 'd_field_t') else 2.e-7
        np.testing.assert_allclose(b[key], a[key], atol=tol, rtol=0., err_msg=key)
    np.testing.assert_allclose(b['d_isomer_shift_mm_s'], cal.alpha*b['drho0'])


def test_contact_auxbasis_tagged_iron():
    from pyscf import dft

    mol = gto.M(atom='Fe1 0 0 0', charge=3, spin=5, basis=mb.romelt_basis(), verbose=0)
    results = []
    for gpu in (False, True):
        mf = dft.UKS(mol, xc='TPSS')
        if gpu:
            mf = mf.to_gpu()
        mf = mf.density_fit(auxbasis=mb.contact_auxbasis(mol))
        mb.configure_grid(mf, radial=180, angular=302)
        mf.run(conv_tol=1.e-11, conv_tol_grad=2.e-7)
        assert mf.converged and mf.with_df.auxmol.nao == 100
        row, = mb.analyze(mf, geometry='atomic')
        assert row['isomer_shift_mm_s'] is None
        results.append(row)
    ref, device = results
    assert device['protocol'] == ref['protocol']
    assert 'FE S UNCONTRACTED' in ref['protocol'].density_fitting
    assert abs(device['rho0']-ref['rho0']) < 2.e-5


def test_gpu_switching_hyperfine():
    from gpu4pyscf import scf as gscf
    from electrolites import magrelax as mr
    from electrolites.mossbauer_dynamics import Switching

    mol = gto.M(atom='Fe 0 0 0', basis=mb.romelt_basis(), charge=3, spin=5, verbose=0)
    # Independent CPU/GPU SCF and analysis, followed by the same host solve.
    pop = mr.population([0., .01], [[0., 4.e7], [0., 0.]], 9.)
    spectra = []
    for backend in (scf, gscf):
        mf = backend.UHF(mol).run(conv_tol=1.e-11)
        assert mf.converged
        site = mb.analyze(mf, spin=[0., 0., 2.5])[0]
        chain = Switching.from_hyperfine(site, pop, [[0., 0., 2.5], [0., 0., -2.5]],
                                         shift_mm_s=0.)
        spectra.append(chain.spectrum(np.linspace(-10., 10., 801)))
    np.testing.assert_allclose(*spectra, atol=1.e-5)
