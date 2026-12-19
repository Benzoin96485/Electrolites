"""Core-pair selection through direct and fitted CUDA exchange."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import rocis, rocis_soc

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('ks', [False, True])
def test_gpu(ks, fit):
    from gpu4pyscf import dft as gdft, scf as gscf
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962',
                basis='def2-svp', spin=1, verbose=0)

    def reference(module, ks_module):
        mf = ks_module.ROKS(mol, xc='PBE0') if ks else module.ROHF(mol)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        return mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=150)

    cpu, gpu = reference(scf, dft), reference(gscf, gdft)
    opts = dict(pno=rocis.CorePNO(atoms=(0,), cutoff=1.e-7), block_size=3,
                dftcis='default' if ks else None)
    win = (2, 4, 0, -1)
    mat = rocis.matrices(gpu, orbwin=win, **opts)
    assert isinstance(mat['hamiltonian'], cp.ndarray)
    a, b = (rocis.analyze(mf, 8, higher=5, orbwin=win, **opts) for mf in (cpu, gpu))
    assert b['backend'] == 'gpu'
    p, q = a['pno'], b['pno']
    assert 1 < p['retained'] == q['retained'] < len(q['virtual'])
    np.testing.assert_allclose(p['occupations'], q['occupations'], rtol=1.e-5, atol=1.e-12)
    np.testing.assert_allclose(a['energy'], b['energy'], rtol=0., atol=3.e-7)
    np.testing.assert_allclose(a['higher']['energy'], b['higher']['energy'], rtol=0., atol=3.e-7)
    np.testing.assert_allclose(a['f_length'], b['f_length'], rtol=0., atol=3.e-7)
    ref, got = (rocis_soc.l_edge(mf, (2, 4), 8, higher=5, somf_device=device, **opts)
                for mf, device in ((cpu, 'cpu'), (gpu, 'gpu')))
    assert got['somf_device'] == 'gpu'
    np.testing.assert_allclose(got['energies'], ref['energies'], rtol=0., atol=3.e-7)
    np.testing.assert_allclose(got['l3_hole']+got['l2_hole'], got['core_hole'], atol=1.e-9)


def test_gpu_localized_cores():
    from gpu4pyscf import scf as gscf
    mol = gto.M(atom='N 0 0 0; N 0 0 1.13', charge=1, spin=1, basis='def2-svp', verbose=0)
    cpu = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    gpu = gscf.ROHF(mol)
    gpu.mo_coeff, gpu.mo_occ = cp.asarray(cpu.mo_coeff), cp.asarray(cpu.mo_occ)
    gpu.converged = cpu.converged
    sel = rocis.CorePNO(atoms=(0,), localize=True, include_virtual=(7, 8))
    a, b = (rocis.analyze(mf, 6, orbwin=(0, 1, 0, -1), pno=sel) for mf in (cpu, gpu))
    assert a['pno']['core_rotation'].shape == (2, 1)
    assert a['pno']['retained'] > a['pno']['pno_rank']
    np.testing.assert_allclose(a['pno']['occupations'], b['pno']['occupations'],
                               rtol=1.e-6, atol=1.e-13)
    np.testing.assert_allclose(a['energy'], b['energy'], rtol=0., atol=3.e-7)
