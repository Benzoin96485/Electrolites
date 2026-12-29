"""Host contractions of the shared FIC/SC engine used by selected CI."""
import numpy as np
import pytest
from pyscf import gto, mcscf, mrpt, scf

cp = pytest.importorskip('cupy')
from electrolites import caspt2_gpu as C, mrpt2_ref as ref  # noqa: E402
from electrolites.fic_nevpt2_gpu import FICNEVPT2          # noqa: E402

CH4 = 'C .02 -.01 .03; H .63 .62 .64; H -.66 -.61 .60; H -.62 .65 -.63; H .60 -.64 -.69'


def _reference(spin):
    mol = gto.M(atom=CH4, basis='sto-3g', spin=spin, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    mc = mcscf.CASCI(mf, 4, 4)
    mc.fcisolver.conv_tol = 1.e-13
    mc.kernel()
    return mc


@pytest.mark.parametrize('spin', [0, 2])
def test_host_against_explicit_dyall(spin, monkeypatch):
    mc = _reference(spin)
    exact = ref.Reference(mc.mol, mc.mo_coeff, mc.ci, mc.ncore, mc.ncas, mc.nelecas)
    e, classes = ref.solve(*exact.build('dyall'), coupled=False)

    def unexpected(*args, **kw):
        pytest.fail('host FIC-NEVPT2 requested device work')

    for fn in ('dyall_strings', '_free_bytes'):
        monkeypatch.setattr(C, fn, unexpected)
    monkeypatch.setattr(cp, 'asarray', unexpected)
    pt = FICNEVPT2(mc)
    assert pt.backend == 'gpu'
    pt.backend, pt.spin_project = 'cpu', False
    pt.metric, pt.thresh, pt.dthresh = 'molcas', 1.e-10, 0.
    assert abs(pt.kernel() - e) < 1.e-10
    assert max(abs(pt.e_class[k]-classes[k]) for k in classes) < 1.e-10
    assert all(isinstance(x, np.ndarray) for x in pt.amplitudes)
    if spin == 0:
        assert abs(pt.e_corr_sc - mrpt.NEVPT(mc).kernel()) < 1.e-9
    pair = np.array([pt.e_corr, pt.e_corr_sc])
    pt.h_class, pt.h_block_size = 'blocks', 1
    pt.kernel()
    assert pt._subs.h is not None
    assert abs(pair-[pt.e_corr, pt.e_corr_sc]).max() < 1.e-12
    pt.backend = 'auto'
    with pytest.raises(ValueError, match='backend'):
        pt.kernel()


def test_density_fit_cpu_gpu():
    if not cp.cuda.is_available():
        pytest.skip('CUDA required for the independent backend comparison')
    pt = FICNEVPT2(_reference(0), nfrozen=1, density_fit=True,
                   auxbasis='weigend', backend='cpu')
    pt.kernel()
    e = np.array([pt.e_corr, pt.e_corr_sc])
    pt.backend = 'gpu'
    pt.kernel()
    assert all(isinstance(x, cp.ndarray) for x in pt.amplitudes)
    assert abs(e-[pt.e_corr, pt.e_corr_sc]).max() < 1.e-9
