"""Direct CPU/CUDA DFT/ROCIS projections and independent dense cross-checks."""
import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import rocis, rocis_convergence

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
def test_compact_projection(xc, spin, atom, fit):
    from gpu4pyscf import dft as gpu_dft
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)

    def solve(module):
        mf = module.ROKS(mol, xc=xc)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        mf.grids.level = 3
        return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)

    cpu, gpu = solve(dft), solve(gpu_dft)
    opt = dict(orbwin=(0, 4, 0, -1), block_size=3, dftcis='default',
               pno=rocis.CorePNO(core=(0,), cutoff=1.e-8, project_dft=True))
    h = rocis.matrices(gpu, **opt)['hamiltonian']
    assert isinstance(h, cp.ndarray)
    report = rocis_convergence.analyze(gpu, 5, **opt)
    point = report['points'][0]
    assert report['backend'] == 'gpu'
    assert point['matrix_error'] < 1.e-9
    ref, got = (rocis.analyze(mf, 5, higher=3, **opt) for mf in (cpu, gpu))
    assert 1 < ref['pno']['retained'] == got['pno']['retained'] < 19
    for key in ('energy', 'f_length'):
        np.testing.assert_allclose(got[key], point['projected'][key], atol=2.e-8, rtol=0.)
        np.testing.assert_allclose(got[key], ref[key], atol=5.e-7, rtol=0.)
    np.testing.assert_allclose(got['higher']['energy'], ref['higher']['energy'],
                               atol=5.e-7, rtol=0.)
