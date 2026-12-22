"""ROHF, spin-orbit interaction and RIXS grid checks on a CUDA device."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import rocis_rixs

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('soc,fit,polarized', [
    (False, False, False), (False, True, True), (True, True, False), (True, False, True)])
def test_gpu(soc, fit, polarized):
    from gpu4pyscf import scf as gpu_scf
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
                basis='def2-svp', spin=1, verbose=0)

    def calculate(module, device):
        mf = module.ROHF(mol)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        # The direct GPU energy can fluctuate by several 1e-12 Eh even
        # below a 1e-10 orbital gradient. Check stationarity independently.
        mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)
        result = rocis_rixs.analyze(mf, (2, 4, 5, 7, 0, 10), higher=12 if soc else 0,
                                    soc_scale=float(soc), somf_device=device)
        assert result['orbital_residual'] < 1.e-8
        return result

    ref, got = calculate(scf, 'cpu'), calculate(gpu_scf, 'gpu')
    assert got['backend'] == 'gpu'
    np.testing.assert_allclose(ref['energies'], got['energies'], atol=2.e-7, rtol=0.)
    np.testing.assert_array_equal(ref['intermediate'], got['intermediate'])
    np.testing.assert_array_equal(ref['inelastic'], got['inelastic'])
    opts = dict(gamma_ev=.55, fwhm_ev=.37, elastic=True, block_size=7)
    if polarized:
        opts.update(polarization=([0., 0., 1.], np.array([1., 1j, 0.])/np.sqrt(2)),
                    emission_ev=np.linspace(124., 145., 47))
    else:
        opts.update(loss_ev=np.linspace(-1., 15., 53))
    x = np.linspace(132., 146., 51)
    cpu, gpu = [rocis_rixs.spectrum(r, x, **opts) for r in (ref, got)]
    replay = rocis_rixs.spectrum(got, x, device='cpu', **opts)
    assert gpu['backend'] == 'gpu' and replay['backend'] == 'cpu'
    assert cpu['total'].max() > 0
    for key in ('direct', 'total', 'interference'):
        assert type(gpu[key]) is np.ndarray
        assert np.max(abs(gpu[key]-cpu[key])) < 4.e-5*cpu['total'].max()
        assert np.max(abs(gpu[key]-replay[key])) < 2.e-12*gpu['total'].max()


def test_gpu_scan():
    from gpu4pyscf import scf as gpu_scf
    from electrolites import rocis_convergence
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
                basis='def2-svp', spin=1, verbose=0)
    mf = gpu_scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)
    win = (2, 4, 5, 7, 0, 10)
    opts = dict(complete_multiplets=True, soc_scale=1.)
    parent = rocis_rixs.analyze(mf, win, higher=12, **opts)
    n = parent['sectors'][0]['retained_roots']
    counts = [(None, 0, 0), (n-4, 6, 0), (n-8, 12, 0), (3, 0, 0)]
    x, y = np.linspace(132., 146., 31), np.linspace(-1., 15., 29)
    widths = dict(gamma_ev=.55, fwhm_ev=.37, polarization=([0., 0., 1.], [1., 0., 0.]),
                  elastic=True, block_size=7)
    gpu = rocis_convergence.rixs(parent, counts, x, y, **widths)
    cpu = rocis_convergence.rixs(parent, counts, x, y, device='cpu', **widths)
    assert gpu['backend'] == 'gpu' and cpu['backend'] == 'cpu'
    assert 'excluded' in gpu['points'][-1] and 'excluded' in cpu['points'][-1]
    # Each backend diagonalizes the reduced block with its own eigensolver.
    # This weak polarized map differed by up to 3.4e-12 of its peak.
    scale = gpu['reference']['total'].max()
    for a, b in zip(gpu['points'][:-1], cpu['points'][:-1]):
        np.testing.assert_array_equal(a['intermediate'], b['intermediate'])
        for key in ('total', 'direct', 'interference'):
            assert type(a[key]) is np.ndarray
            assert np.max(abs(a[key]-b[key])) < 1.e-11*scale
    point = gpu['points'][1]
    exact = rocis_rixs.analyze(mf, win, point['retained'][0], higher=point['retained'][1], **opts)
    maps = rocis_rixs.spectrum(exact, x, y, **widths)
    # The separate solve rebuilds the SOC integrals on the device. Its
    # reduction order alone changed this map by about 1.3e-11 of the peak.
    for key in ('total', 'direct', 'interference'):
        assert np.max(abs(point[key]-maps[key])) < 1.e-10*maps['total'].max()


def test_gpu_scan_widths():
    from gpu4pyscf import scf as gpu_scf
    from electrolites import rocis_convergence
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
                basis='def2-svp', spin=1, verbose=0)
    mf = gpu_scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)
    parent = rocis_rixs.analyze(mf, (2, 4, 5, 7, 0, 10), higher=12, soc_scale=1.,
                                complete_multiplets=True)
    assert parent['backend'] == 'gpu' and type(parent['hole_operators']) is np.ndarray
    n = parent['sectors'][0]['retained_roots']
    counts = [(None, 12, 0), (n-4, 6, 0), (n-8, 12, 0)]
    x, y = np.linspace(132., 146., 31), np.linspace(-1., 15., 29)
    widths = dict(gamma_ev={'L2': .9, 'L3': .3}, fwhm_ev=.37, elastic=True)
    gpu = rocis_convergence.rixs(parent, counts, x, y, **widths)
    cpu = rocis_convergence.rixs(parent, counts, x, y, device='cpu', **widths)
    assert gpu['backend'] == 'gpu' and cpu['backend'] == 'cpu'
    scale = gpu['reference']['total'].max()
    for a, b in zip(gpu['points'], cpu['points']):
        assert type(a['gamma_ev']) is np.ndarray
        np.testing.assert_allclose(a['gamma_ev'], b['gamma_ev'], atol=1.e-12)
        for key in ('total', 'direct', 'interference'):
            assert np.max(abs(a[key]-b[key])) < 1.e-11*scale


def test_gpu_windows():
    from gpu4pyscf import scf as gpu_scf
    from electrolites import rocis_convergence
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
                basis='def2-svp', spin=1, verbose=0)
    mf = gpu_scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)
    opts = dict(complete_multiplets=True, soc_scale=1.)
    parent = rocis_rixs.analyze(mf, (2, 4, 5, 7, 0, 14), higher=36, **opts)
    windows = [(2, 4, 5, 7, 0, 10), (2, 4, 7, 7, 0, 14)]
    x, y = np.linspace(132., 146., 31), np.linspace(-1., 15., 29)
    gpu = rocis_convergence.rixs_windows(parent, windows, x, y, fwhm_ev=.37)
    cpu = rocis_convergence.rixs_windows(parent, windows, x, y, fwhm_ev=.37, device='cpu')
    assert gpu['backend'] == 'gpu' and cpu['backend'] == 'cpu'
    for w, a, b in zip(windows, gpu['points'], cpu['points']):
        ref = rocis_rixs.analyze(mf, w, higher=a['retained'][1], **opts)
        maps = rocis_rixs.spectrum(ref, x, y, fwhm_ev=.37)
        np.testing.assert_allclose(a['energies']-a['ground_shift'], ref['energies'],
                                   atol=2.e-12, rtol=0.)
        np.testing.assert_array_equal(a['intermediate'], ref['intermediate'])
        for key in ('total', 'direct', 'interference'):
            assert type(a[key]) is np.ndarray
            for other in (b, maps):
                assert np.max(abs(a[key]-other[key])) < 5.e-11*maps['total'].max()


def test_gpu_width_mixing():
    from gpu4pyscf import scf as gpu_scf
    from benchmarks.rocis_rixs_mixing import solve
    from electrolites import rocis_convergence
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
                basis='def2-svp', spin=1, verbose=0)
    mf = gpu_scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9, max_cycle=150)
    parent = rocis_rixs.analyze(mf, (2, 4, 5, 7, 0, 14), higher=36, soc_scale=1.,
                                complete_multiplets=True)
    x, y = np.linspace(132., 146., 31), np.linspace(-1., 15., 29)
    widths = {'L2': 2., 'L3': .2}
    opts = dict(gamma_ev=widths, fwhm_ev=.37, mix_widths=True)
    gpu, cpu = (rocis_rixs.spectrum(parent, x, y, device=d, **opts) for d in ('gpu', 'cpu'))
    exact = solve(parent, x, y, widths, .37)
    assert gpu['backend'] == 'gpu' and gpu['poles']['condition'] > 1.5
    assert np.max(abs(gpu['total']-exact)) < 1.e-11*exact.max()
    a, b = (rocis_convergence.rixs_windows(parent, [(2, 4, 5, 7, 0, 10)], x, y, device=d,
                                           **opts)['points'][0] for d in ('gpu', 'cpu'))
    for key in ('total', 'direct', 'interference'):
        assert type(gpu[key]) is np.ndarray
        assert np.max(abs(gpu[key]-cpu[key])) < 1.e-11*exact.max()
        assert np.max(abs(a[key]-b[key])) < 1.e-11*exact.max()


def test_gpu_open_lower():
    """Contracted S-1 with open-shell donors on the device and the host."""
    from gpu4pyscf import scf as gpu_scf
    from electrolites import rocis
    mol = gto.M(atom='C 0 0 0; H 0 .96 .56; H .1 -.96 .56', basis='def2-svp', spin=2, verbose=0)
    gpu_mf = gpu_scf.ROHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=150)
    window = (0, 0, 1, 4, 0, 7)
    opts = dict(higher=9, lower=24, lower_space='contracted', soc_scale=1.,
                complete_multiplets=True)
    x, y = np.linspace(270., 300., 31), np.linspace(-1., 25., 29)
    a = rocis_rixs.analyze(gpu_mf, window, **opts)
    cpu_mf = gpu_mf.to_cpu()
    b = rocis_rixs.analyze(cpu_mf, window, **opts)
    assert a['backend'] == 'gpu' and b['backend'] == 'cpu'
    np.testing.assert_allclose(a['energies'], b['energies'], atol=1.e-10)
    ma, mb = (rocis_rixs.spectrum(r, x, y, gamma_ev=.4, fwhm_ev=.4) for r in (a, b))
    assert np.max(abs(ma['total']-mb['total'])) < 1.e-7*mb['total'].max()
    h, g = (rocis.matrices(m, orbwin=window, spin_change=-1, lower_space='contracted')['hamiltonian']
            for m in (gpu_mf, cpu_mf))
    np.testing.assert_allclose(h.get(), g, atol=1.e-10)
