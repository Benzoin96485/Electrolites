"""UHF GPU density, spin-block QRO HFLD and isolated determinant checks."""

import numpy as np
import pytest
from pyscf import gto, scf

cp = pytest.importorskip('cupy')
if not cp.is_available():
    pytest.skip('requires a CUDA device', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from benchmarks.hfld_led import CASES, calculate, inputs  # noqa: E402
from electrolites.dlpno.ref_uhf import qro  # noqa: E402
from electrolites.hfld import HFLD, _qro_energy  # noqa: E402


@pytest.mark.parametrize('mode', ['average', 'spin_blocks'])
def test_qro_real_gpu_density(mode):
    mol = gto.M(atom='C 0 0 0; H .14 .97 .36; H -.09 -.85 .63',
                spin=2, basis='def2-svp', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
    assert mf.converged
    gpu = mf.to_gpu()
    assert isinstance(gpu.make_rdm1(), cp.ndarray)
    c, nd, ns = qro(gpu, qro_fock=mode)
    ref, d, s = qro(mf, qro_fock=mode)
    assert (nd, ns) == (d, s) == (3, 2)
    for n in (1, nd, nd+ns):
        np.testing.assert_allclose(c[:, :n] @ c[:, :n].T, ref[:, :n] @ ref[:, :n].T,
                                   rtol=0, atol=5e-10)
    assert abs(_qro_energy(mf, qro_fock=mode)-_qro_energy(gpu, qro_fock=mode)) < 1e-9


def test_qro_gpu_hfld_and_interaction(monkeypatch):
    from electrolites import hfld

    mf, groups, opts = inputs('heoh')
    opts['qro_fock'] = 'spin_blocks'
    s, x, ld = calculate(mf, groups, opts, gpu=False, localizer='boys')
    d = HFLD(mf.to_gpu(), groups, strong_model='pair_domain', led=True,
             reference='qro', uhf_stability=None, **opts)
    d.kernel()
    assert d.solver.qro_fock == d.qro_fock == 'spin_blocks'
    assert abs(d.e_tot-(s.e_ref+ld)) < 1e-9
    assert abs(d.e_corr-ld) < 1e-10
    assert abs(d.excitations.singles.sum()-x.singles.sum()) < 1e-10
    assert abs(d.excitations.singles.sum()-CASES['heoh']['singles']) < 3e-8
    np.testing.assert_array_equal(d.electrons, [[1, 1], [5, 4]])
    # The isolated QRO determinant itself cannot distinguish the two
    # canonicalizations. Check propagation explicitly as well as its energy.
    calls = []

    def isolated(monomer, *, qro_fock):
        calls.append((monomer.mol.nelec, qro_fock))
        return _qro_energy(monomer, qro_fock=qro_fock)

    monkeypatch.setattr(hfld, '_qro_energy', isolated)
    result = d.interaction([0, 0])
    assert calls == [((5, 4), 'spin_blocks')]
    assert abs(d.e_tot-result.isolated.sum()-result.e_int) < 1e-10
    assert abs(d.hf_led.energy-d.e['determinant']) < 1e-10


def test_qro_gpu_hfld_rejects_non_uhf():
    mf, groups, _ = inputs('heoh', rohf=True)
    with pytest.raises(ValueError, match='UHF'):
        HFLD(mf, groups, qro_fock='spin_blocks')
    with pytest.raises(ValueError, match='qro_fock'):
        HFLD(mf, groups, qro_fock='beta')
