"""Contracted generalized eigensystem and nonorthogonal field controls."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks.fic_mrci_projected import check
from benchmarks.fic_mrci_transitions import references
from electrolites import fic_mrci_projected as det
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_mrci_spin_projected import project


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _check(name, fit, method, backend):
    refs = references(name, fit, rotated=False)
    roots, model, z, errors = check(refs, method, backend, True, contracted=True)
    assert np.max(errors) < 1.e-8, errors
    assert_allclose(model.spins, [0., 0., 1.])
    s, h, c = model.overlap, model.hamiltonian, model.coefficients
    assert_allclose(np.diag(h), [r.e_tot for r in roots], atol=1.e-10, rtol=0.)
    assert_allclose(c.T @ s @ c, np.eye(3), atol=1.e-10, rtol=0.)
    assert_allclose(h @ c, (s @ c)*model.energies, atol=1.e-10, rtol=0.)
    if name == 'lih':
        assert abs(s[0, 1]) > .005
        assert model.energies[0] < h[0, 0]-.0001
    direct = det.project(roots)
    assert_allclose(h, direct.hamiltonian, atol=1.e-10, rtol=0.)
    assert_allclose(s, direct.overlap, atol=1.e-10, rtol=0.)
    tr = model.transition(2, 1)
    assert_allclose(tr.spin_blocks(True), direct.transition(2, 1).spin_blocks(True),
                    atol=1.e-10, rtol=0.)
    so = model.state_interaction(z)
    assert so.metadata['spin_free_projection'] and so.metadata['contracted_spin_tensors']
    assert not so.metadata['all_electron_vectors']
    assert_allclose(so.soc[2, 1], tr.one_body(1j*z, spin=True, ao_repr=True), atol=1.e-11)
    return roots, model, z


@pytest.mark.parametrize('name, fit, method', [
    ('lih', False, 'mrci'), ('beh2', True, 'ddci3'), ('water', False, 'mrci'),
])
def test_nonorthogonal(name, fit, method):
    roots, model, z = _check(name, fit, method, 'cpu')
    if name == 'lih':
        with pytest.raises(ValueError, match='minimum overlap'):
            project(roots, overlap_tol=.99)
        # The frozen/nuclear constant multiplies the full overlap.
        moved = project([replace(r, e_ref=r.e_ref+.023) for r in roots])
        assert_allclose(moved.hamiltonian, model.hamiltonian+.023*model.overlap,
                        atol=1.e-10, rtol=0.)
        assert_allclose(moved.energies, model.energies+.023, atol=1.e-10, rtol=0.)
    if name == 'beh2':
        other = project([roots[1], roots[2], roots[0]])
        assert_allclose(other.spins, [0., 1., 0.])
        assert_allclose(other.energies, model.energies[[0, 2, 1]], atol=1.e-10, rtol=0.)
        assert_allclose(other.state_interaction(z).energies, model.state_interaction(z).energies,
                        atol=1.e-10, rtol=0.)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, method', [('lih', False, 'ddci3'), ('beh2', True, 'mrci')])
def test_gpu(name, fit, method):
    _check(name, fit, method, 'gpu')


def test_zero_external_and_guards():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2)
    mc.fcisolver.nroots = 2
    mc.kernel()
    a, b = [fic_mrci(mc, root=i) for i in (0, 1)]
    p = project([a])
    assert_allclose(p.transition(0, 0).make_rdm1(), a.make_rdm1(), atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='dependent'):
        project([a, a])
    with pytest.raises(ValueError, match='pure'):
        project([a, b])
    with pytest.raises(ValueError, match='one CI method'):
        project([a, replace(a, method='ddci3')])
    with pytest.raises(ValueError, match='overlap_tol'):
        project([a], overlap_tol=0.)
    with pytest.raises(ValueError, match='out of range'):
        p.transition(0, True)
    with pytest.raises(ValueError, match='out of range'):
        p.transition(-1, 0)
    with pytest.raises(MemoryError, match='max_memory'):
        project([a], max_memory=1.e-8)
    with pytest.raises(ArithmeticError, match='diagonal energy'):
        project([replace(a, e_corr=a.e_corr+.02)])
