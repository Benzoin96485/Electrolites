"""Compare GPU and CPU nuclear response and check a native GPU SCF."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

import electrolites
from benchmarks.efg_hfc_grad import COORDS, DIRECTION, TightDIIS
from electrolites import efg_hfc as eh

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def _driver(spin, xc, coord=COORDS):
    mol = gto.M(atom=list(zip(('N' if spin else 'O', 'H', 'H'), coord)),
                basis='def2-svp', unit='Bohr', spin=spin, verbose=0)
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
        return mf
    return (scf.UHF if spin else scf.RHF)(mol)


@pytest.mark.parametrize('spin,xc,fitted', [
    (1, None, False), (0, None, False), (1, 'pbe0', False), (0, 'pbe0', False),
    (1, 'pbe0', True), (1, 'tpss', False), (1, 'svwn', False),
])
def test_response(spin, xc, fitted):
    electrolites.enable('efg_hfc')
    mf = _driver(spin, xc)
    if fitted:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    cpu = eh.gradients(mf, tol=1e-11)
    device = mf.to_gpu()
    dm = device.make_rdm1().copy()
    gpu = eh.gradients(device, tol=1e-11)
    cp.testing.assert_array_equal(dm, device.make_rdm1())
    for a, b in zip(cpu, gpu):
        assert b['backend'] == 'gpu' and b['response_residual'] < 1e-8
        for k, val in a.items():
            if isinstance(val, np.ndarray):
                assert isinstance(b[k], np.ndarray)
                np.testing.assert_allclose(val, b[k], atol=4e-6 if k.startswith('dA') else 1e-8,
                                           rtol=0, err_msg=k)


def test_native_gpu_displacements():
    def driver(h):
        mf = _driver(1, 'pbe0', COORDS+h*DIRECTION).to_gpu()
        mf.direct_scf = False
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150)
        assert mf.converged and isinstance(mf.mo_coeff, cp.ndarray)
        return mf

    results = eh.gradients(driver(0), atoms=[0], tol=1e-11)[0]
    h = .003
    moved = [driver(s*h) for s in (-1, 1)]
    minus, plus = [eh.efg(f, atoms=[0])[0] | eh.hfc(f, atoms=[0])[0] for f in moved]
    for k, tol in [('A', .002), ('V', 2e-5), ('rho0', 1e-5)]:
        value = np.einsum('ax...,ax->...', results['d'+k], DIRECTION)
        np.testing.assert_allclose(value, (plus[k]-minus[k])/(2*h), atol=tol, rtol=0)


def _pcm(mf, method, surface, native=False):
    if native:
        from gpu4pyscf import solvent
        mf = mf.to_gpu()
    else:
        from pyscf import solvent
    mf = solvent.PCM(mf)
    mf.with_solvent.method = method
    mf.with_solvent.surface_discretization_method = surface
    mf.with_solvent.lebedev_order = 11
    mf.with_solvent.eps = 80.151
    mf.direct_scf = False
    mf.diis_space = 12
    if not native:
        mf.DIIS = TightDIIS
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=250)
    if not native:
        del mf.DIIS
    assert mf.converged
    return mf


@pytest.mark.parametrize('spin,xc,method,surface,fitted', [
    (1, 'B3LYP5', 'COSMO', 'ISWIG', False), (0, 'pbe0', 'COSMO', 'SWIG', False),
    (0, None, 'C-PCM', 'SWIG', False), (1, None, 'C-PCM', 'ISWIG', False),
    (1, 'B3LYP5', 'IEF-PCM', 'SWIG', False), (0, None, 'SS(V)PE', 'ISWIG', False),
    (1, 'B3LYP5', 'COSMO', 'ISWIG', True),
])
def test_equilibrium_pcm(spin, xc, method, surface, fitted):
    base = _driver(spin, xc)
    if fitted:
        base = base.density_fit(auxbasis='def2-universal-jkfit')
    mf = _pcm(base, method, surface)
    device = mf.to_gpu()
    controls = (True, False) if spin and method == 'COSMO' and not fitted else (True,)
    for moving in controls:
        cpu = eh.gradients(mf, grid_response=moving, tol=1e-11)
        gpu = eh.gradients(device, grid_response=moving, tol=1e-11)
        assert not device.with_solvent.equilibrium_solvation
        for a, b in zip(cpu, gpu):
            assert b['backend'] == 'gpu' and b['response_residual'] < 1e-8
            assert b['solvent'] == a['solvent']
            assert b['grid_response'] == a['grid_response'] == bool(xc and moving)
            for k, val in a.items():
                if isinstance(val, np.ndarray):
                    tol = 2e-5 if k.startswith('dA') else 2e-8
                    np.testing.assert_allclose(val, b[k], atol=tol, rtol=0, err_msg=k)


def test_native_cosmo_displacements():
    def driver(h):
        return _pcm(_driver(1, 'B3LYP5', COORDS+h*DIRECTION), 'COSMO', 'ISWIG', True)

    def static(h):
        f = driver(h)
        tensor = eh.efg(f, atoms=[0])[0]
        # Independent point evaluation of the contact density on the host
        # with the fully relaxed density matrix from this GPU SCF.
        ao = f.mol.eval_gto('GTOval', f.mol.atom_coords()[:1])[0]
        rho = ao @ cp.asnumpy(f.make_rdm1().sum(axis=0)) @ ao
        np.testing.assert_allclose(tensor['rho0'], rho, atol=1e-9, rtol=0)
        return dict(V=tensor['V'], rho0=rho)

    mf = driver(0)
    assert isinstance(mf.mo_coeff, cp.ndarray)
    r = eh.efg_grad(mf, atoms=[0], tol=1e-11)[0]
    assert r['solvent']['equilibrium']
    central = []
    for h in (.008, .004):
        minus, plus = [static(s*h) for s in (-1, 1)]
        central.append({k: (plus[k]-minus[k])/(2*h) for k in ('V', 'rho0')})
    for key in ('V', 'rho0'):
        value = np.einsum('ax...,ax->...', r['d'+key], DIRECTION)
        ref = (4*central[1][key]-central[0][key])/3
        np.testing.assert_allclose(value, ref, atol=1e-6, rtol=0)
