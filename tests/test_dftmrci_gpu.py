"""RI-C, selected-space Hamiltonian products and eigensolves on CUDA."""
import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import dftmrci as ci
from electrolites import dftmrci_io as io

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('CUDA device required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('CUDA device required', allow_module_level=True)


@pytest.fixture(scope='module')
def formaldehyde():
    mol = gto.M(atom='C 0 0 0; O 0 0 1.208; H 0 -.943 -.592; H 0 .943 -.592',
                basis='def2-svp', verbose=0)
    return dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-10)


@pytest.mark.parametrize('spin,model', [(0, 'r2016'), (1, 'r2016_short')])
def test_cpu_gpu_selected_states(formaldehyde, spin, model):
    mf = formaldehyde
    kwargs = dict(nroots=5, spin=spin, model=model, auxbasis='def2-svp-ri')
    host = ci.kernel(mf, 4, 4, **kwargs)
    gpu = ci.kernel(mf, 4, 4, **kwargs, backend='gpu')
    np.testing.assert_allclose(gpu.data.bkji, host.data.bkji, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(gpu.configs, host.configs)
    np.testing.assert_allclose(gpu.e_tot, host.e_tot, atol=1e-10, rtol=0)
    np.testing.assert_allclose(gpu.weights, host.weights, atol=1e-9, rtol=0)
    np.testing.assert_allclose(gpu.oscillator_strength(), host.oscillator_strength(),
                               atol=1e-10, rtol=0)


def test_gpu4pyscf_orbitals_and_export(tmp_path):
    pytest.importorskip('gpu4pyscf')
    mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='bhandhlyp').to_gpu().run(conv_tol=1e-10)
    assert isinstance(mf.mo_coeff, cp.ndarray)
    info = io.from_rks(mf, 'def2-svp-ri', backend='gpu')
    io.write_interface(tmp_path/'water', info)
    data = io.read_interface(tmp_path/'water')
    assert data.max_eri_error() < 5e-10
    restored = ci.kernel(data, 4, 4, nroots=4)
    fresh = ci.kernel(mf, 4, 4, nroots=4, auxbasis='def2-svp-ri', backend='gpu')
    np.testing.assert_allclose(restored.e_tot, fresh.e_tot, atol=1e-10, rtol=0)


@pytest.mark.parametrize('spin', [0, 1])
def test_sparse_cupy_roots_and_transition_links(formaldehyde, monkeypatch, spin):
    pytest.importorskip('numba')
    from scipy.sparse import csr_matrix
    data = io.from_rks(formaldehyde, 'def2-svp-ri')
    options = dict(nroots=5, spin=spin, nmo=12, frozen=2, max_det=30000, engine='links',
                   window=1.8)
    host = ci.kernel(data, 4, 4, **options)
    assert host.ncsf > 400
    original = csr_matrix.toarray

    def checked(matrix, *args, **kwargs):
        assert matrix.shape[0] <= 400
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, 'toarray', checked)
    gpu = ci.kernel(data, 4, 4, backend='gpu', **options)
    np.testing.assert_allclose(gpu.e_tot, host.e_tot, atol=1e-10, rtol=0)
    np.testing.assert_allclose(abs(host.overlap(gpu)), np.eye(5), atol=1e-7, rtol=0)
    np.testing.assert_allclose(gpu.oscillator_strength(), host.oscillator_strength(),
                               atol=1e-8, rtol=0)
    assert max(gpu.residuals) < 1e-9

@pytest.mark.parametrize('spin,reg', [(0, 'isa'), (1, 'sigmap')])
def test_perturbative_cpu_gpu(formaldehyde, spin, reg):
    pytest.importorskip('numba')
    from electrolites import dftmrci2 as pt

    data = io.from_rks(formaldehyde, 'def2-svp-ri')
    kwargs = dict(nroots=5, spin=spin, regularizer=reg,
                  refinement=pt.Refinement(max_cycles=2), max_det=60000)
    host = pt.kernel(data, 4, 4, **kwargs)
    gpu = pt.kernel(data, 4, 4, backend='gpu', **kwargs)
    assert gpu.space.matrix is None
    assert [h.nref for h in gpu.history] == [h.nref for h in host.history]
    np.testing.assert_allclose(gpu.e_tot, host.e_tot, atol=2e-10, rtol=0)
    np.testing.assert_allclose(gpu.q_norm, host.q_norm, atol=2e-9, rtol=0)
    np.testing.assert_allclose(gpu.oscillator_strength(), host.oscillator_strength(),
                               atol=2e-9, rtol=0)
    np.testing.assert_allclose(abs(gpu.overlap(host)), np.eye(5), atol=2e-8, rtol=0)


@pytest.mark.parametrize('spin,shift,criterion', [(0, 0., 'configuration'), (1, .005, 'csf')])
def test_pruned_states(formaldehyde, spin, shift, criterion):
    pytest.importorskip('numba')
    from electrolites import dftmrci_pruned as p

    data = io.from_rks(formaldehyde, 'def2-svp-ri')
    options = dict(nroots=5, spin=spin, regfac=shift, criterion=criterion,
                   window=1.2, max_det=60000, nmo=14, frozen=2)
    host = p.kernel(data, 4, 4, **options)
    gpu = p.kernel(data, 4, 4, backend='gpu', **options)
    assert gpu.ncsf < gpu.screening.ncsf
    np.testing.assert_array_equal(gpu.configs, host.configs)
    np.testing.assert_array_equal(gpu.screening.damped, host.screening.damped)
    np.testing.assert_allclose(gpu.e_tot, host.e_tot, atol=1e-10, rtol=0)
    np.testing.assert_allclose(gpu.correction, host.correction, atol=1e-10, rtol=0)
    np.testing.assert_allclose(gpu.screening.fraction, host.screening.fraction, atol=1e-9, rtol=0)
    np.testing.assert_allclose(gpu.oscillator_strength(), host.oscillator_strength(),
                               atol=2e-9, rtol=0)
    np.testing.assert_allclose(abs(gpu.overlap(host)), np.eye(5), atol=1e-8, rtol=0)
