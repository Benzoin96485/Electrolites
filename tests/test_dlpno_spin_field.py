"""Spin and spin-free finite fields on the high-spin determinant."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno.ref_uhf import _reference_fock
from electrolites.dlpno.reference_cpu import CPUUDLPNO


def _check_field(solver, mf, reference):
    s = solver(mf, reference=reference, frozen_core=False, triples=None,
               auxbasis='cc-pvdz-ri', verbose=0)
    h = mf.get_hcore()
    s.setup()
    a, b, e = s.Fa_ao.copy(), s.Fb_ao.copy(), s.e_ref
    c = s.C_ref
    dm = np.stack([c[:, :k] @ c[:, :k].T for k in mf.mol.nelec])
    assert abs(e - scf.UHF(mf.mol).energy_tot(dm=dm)) < 2e-10
    op = mf.mol.intor('int1e_r')[2]
    overlap = mf.get_ovlp()
    # A uniform spin potential leaves the UHF orbitals invariant.
    fields = [0.007*overlap, np.array([0.004*overlap, -0.006*overlap])]
    if reference == 'rohf':
        # For a fixed ROHF determinant also exercise a general spin perturbation.
        fields.append(np.array([.0007*op, -.0013*op]))
    original = mf.get_hcore
    try:
        for v in fields:
            mf.get_hcore = lambda *args, v=v: h + v
            s.setup()
            delta = np.broadcast_to(v, dm.shape)
            np.testing.assert_allclose(np.stack([s.Fa_ao-a, s.Fb_ao-b]), delta,
                                       atol=3e-10, rtol=0)
            assert abs(s.e_ref-e-np.einsum('sij,sji', delta, dm)) < 2e-10
    finally:
        mf.get_hcore = original
    s.setup()
    assert abs(s.e_ref-e) < 2e-10
    np.testing.assert_array_equal(mf.get_hcore(), h)


@pytest.mark.parametrize('reference', ['qro', 'rohf'])
@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_same_reference_in_external_field(reference, device):
    solver = CPUUDLPNO
    if device == 'gpu':
        cp = pytest.importorskip('cupy')
        if not cp.is_available():
            pytest.skip('requires a CUDA device')
        pytest.importorskip('gpu4pyscf')
        from electrolites.dlpno.uhf import UDLPNO
        solver = UDLPNO
    mol = gto.M(atom='Be 0 0 0; H .2 0 1.34', spin=1, basis='sto-3g', verbose=0)
    mf = (scf.UHF if reference == 'qro' else scf.ROHF)(mol).run(conv_tol=1e-12)
    _check_field(solver, mf, reference)


def test_reject_invalid_hamiltonian():
    dm = np.zeros((2, 2, 2))
    for h in (dm[:1], dm[:, :, :1], dm * 1j, np.full_like(dm, np.nan)):
        with pytest.raises(ValueError, match='Hamiltonian'):
            _reference_fock(None, dm, h, np)
