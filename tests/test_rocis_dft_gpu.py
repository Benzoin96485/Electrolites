"""Independent CPU and CUDA ROKS references, ROCIS and spin-orbit absorption."""
import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import rocis, rocis_soc

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('xc,spin,atom', [
    ('PBE', 1, 'N 0 0 0; H 0 .802 .614; H 0 -.803 .617'),
    ('PBE0', 2, 'C 0 0 0; H 0 .96 .56; H 0 -.96 .56'),
])
def test_gpu(xc, spin, atom, fit):
    from gpu4pyscf import dft as gpu_dft
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)

    def solve(module):
        mf = module.ROKS(mol, xc=xc)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        mf.grids.level = 3
        return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)

    cpu, gpu = solve(dft), solve(gpu_dft)
    opts = dict(orbwin=(1, 4, 0, 7), dftcis='default')
    h = rocis.matrices(gpu, block_size=13, **opts)['hamiltonian']
    assert isinstance(h, cp.ndarray)
    np.testing.assert_allclose(cp.linalg.eigvalsh(h).get(),
                               np.linalg.eigvalsh(rocis.matrices(cpu, **opts)['hamiltonian']),
                               rtol=0, atol=2.e-7)
    ref, got = (rocis.analyze(mf, 6, higher=4, multipoles=True, **opts) for mf in (cpu, gpu))
    assert got['backend'] == 'gpu' and got['dftcis'] == (.18, .20, .40)
    for key in ('energy', 'reference_weight', 'f_length', 'f_velocity'):
        np.testing.assert_allclose(got[key], ref[key], rtol=0, atol=2.e-7)
    np.testing.assert_allclose(got['higher']['energy'], ref['higher']['energy'], rtol=0, atol=2.e-7)
    obs = [rocis_soc.analyze(mf, 6, higher=4, somf_device=device, **opts)
           for mf, device in ((cpu, 'cpu'), (gpu, 'gpu'))]
    assert obs[1]['backend'] == 'gpu' and obs[1]['somf_device'] == 'gpu'
    np.testing.assert_allclose(obs[0]['energies'], obs[1]['energies'], rtol=0, atol=2.e-7)
    if spin == 2:
        lower = dict(orbwin=(0, 0, 3, 8), dftcis='default', lower_space='contracted',
                     pno=rocis.CorePNO(core=(0,), cutoff=0., project_dft=True))
        mixed = [rocis_soc.analyze(mf, 6, lower=6, higher=4, somf_device=device, **lower)
                 for mf, device in ((cpu, 'cpu'), (gpu, 'gpu'))]
        assert mixed[1]['sectors'][-1]['dimension'] == 6
        np.testing.assert_allclose(mixed[0]['energies'], mixed[1]['energies'],
                                   rtol=0, atol=2.e-7)
