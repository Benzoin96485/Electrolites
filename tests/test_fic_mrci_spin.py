"""Contracted FIC transitions, model consistency and determinant controls."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf
from pyscf.data import nist

from benchmarks.fic_mrci_spin import check
from benchmarks.fic_mrci_transitions import references
from electrolites import fic_mrci_spin as spin
from electrolites import fic_mrci_transitions as det
from electrolites.fic_mrci import fic_mrci


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _compare(name, fitted, method, q, backend):
    controls = references(name, fitted, rotated=False)
    roots, so, z, errors = check(controls, method, backend, probe=True, davidson=q)
    assert np.max(errors) < 1.e-8, errors
    assert so.metadata['contracted_spin_tensors']
    assert not so.metadata['all_electron_vectors']
    assert so.metadata['davidson'] is q
    a, b, t = roots
    pair = spin.transition(a, b)
    explicit = det.transition(a, b)
    assert_allclose(pair.overlap, explicit.overlap, atol=1.e-11, rtol=0.)
    assert_allclose(pair.spin_blocks(True), explicit.spin_blocks(True), atol=1.e-10, rtol=0.)
    assert_allclose(pair.dipole([.1, -.3, 2.]), pair.dipole(), atol=1.e-10, rtol=0.)
    cross = spin.transition(a, t)
    assert np.max(abs(cross.spin_blocks())) > 1.e-4
    assert_allclose(cross.make_rdm1(), 0., atol=1.e-12, rtol=0.)
    assert_allclose(cross.one_body(1j*z, ao_repr=True, spin=True), so.soc[0, 1],
                    atol=1.e-12, rtol=0.)
    shifts = [a.e_davidson, t.e_davidson] if q else None
    direct = det.state_interaction([a, t], z, shifts=shifts)
    assert_allclose(so.hamiltonian+np.eye(4)*so.offset,
                    direct.hamiltonian+np.eye(4)*direct.offset, atol=1.e-11, rtol=0.)
    if name != 'water':
        assert abs(pair.overlap) > 1.e-6
        with pytest.raises(ValueError, match='orthogonal'):
            spin.state_interaction([a, b], z)
    else:
        assert abs(pair.overlap) < 1.e-10
        assert_allclose(spin.state_interaction([a, b], z).soc, 0., atol=1.e-12)


@pytest.mark.parametrize('name, fit, method, q', [
    ('lih', False, 'mrci', True), ('beh2', True, 'ddci3', False),
    ('water', False, 'mrci', False),
])
def test_determinants(name, fit, method, q):
    _compare(name, fit, method, q, 'cpu')


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, method, q', [
    ('lih', False, 'ddci3', False), ('beh2', False, 'mrci', True),
    ('water', True, 'mrci', False),
])
def test_gpu(name, fit, method, q):
    _compare(name, fit, method, q, 'gpu')


def test_limits_and_active_rotation():
    inputs = references('lih', False)
    a, b, _ = [p.solve('mrci') for p in inputs]
    z = np.zeros((3, a._mol.nao, a._mol.nao))
    with pytest.raises(ValueError, match='spaces'):
        spin.transition(a, b)
    with pytest.raises(ValueError, match='converge'):
        spin.transition(a, replace(a, converged=False))
    with pytest.raises(ValueError, match='one CI'):
        spin.state_interaction([a, replace(a, method='ddci3')], z)
    with pytest.raises(ValueError, match='Hamiltonian'):
        spin.state_interaction([a, replace(a, e_ref=a.e_ref+.01)], z)
    with pytest.raises(ValueError, match='MRCI'):
        spin.state_interaction([replace(a, method='ddci3')], z, davidson=True)
    with pytest.raises(ValueError, match='boolean'):
        spin.state_interaction([a], z, davidson='yes')
    with pytest.raises(ValueError, match='finite'):
        spin.transition(a, a, max_memory=np.inf)
    with pytest.raises(MemoryError, match='max_memory'):
        spin.transition(a, a, max_memory=1.e-8)
    with pytest.raises(ArithmeticError, match='weight'):
        spin.transition(a, replace(a, c0=a.c0*.9))
    with pytest.raises(ValueError, match='MRCI'):
        spin.transition(a, replace(a, method='aqcc'))
    mc = inputs[1].mc
    mo = mc._scf.mo_coeff.copy()
    sl = slice(mc.ncore, mc.ncore+mc.ncas)
    mo[:, sl] = mo[:, sl] @ np.array([[.8, .6], [.6, -.8]])
    mc.kernel(mo)
    rotated = fic_mrci(mc, root=1, conv_tol=1.e-10, max_cycle=200)
    assert_allclose(spin.transition(a, rotated).spin_blocks(True),
                    det.transition(a, rotated).spin_blocks(True), atol=1.e-10, rtol=0.)


def test_one_electron_and_purity():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    a, b = [fic_mrci(mcscf.CASCI(mf, 1, ne).run()) for ne in ((1, 0), (0, 1))]
    assert_allclose(spin.transition(a, b).spin_density()[:, 0, 0], [.5, -.5j, 0.], atol=1.e-12)
    z = np.zeros((3, 1, 1))
    so = spin.state_interaction([a], z)
    assert_allclose(so.zeeman(), nist.G_ELECTRON*so.spin, atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='pure'):
        spin.state_interaction([b], z)
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2)
    mc.fcisolver.nroots = 2
    mc.kernel()
    a, b = [fic_mrci(mc, root=i) for i in (0, 1)]
    tr = spin.transition(a, b)
    assert_allclose(tr.make_rdm1(), 0., atol=1.e-12)
    assert np.linalg.norm(tr.spin_density()[2]) > .1
    with pytest.raises(ValueError, match='pure'):
        spin.state_interaction([a, b], np.zeros((3, 2, 2)))
