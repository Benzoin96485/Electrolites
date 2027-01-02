"""Orthogonal model obtained from individually contracted FIC-CI roots."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks.fic_mrci_projected import check
from benchmarks.fic_mrci_transitions import references
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_mrci_projected import project


def _check(name, fitted, method, backend='cpu'):
    refs = references(name, fitted)
    roots, out, z, errors = check(refs, method, backend, probe=True)
    assert max(errors) < 1.e-8, errors
    assert out.method == method
    assert_allclose(out.spins, [0., 0., 1.])
    s, h, c = out.overlap, out.hamiltonian, out.coefficients
    assert_allclose(np.diag(h), [r.e_tot for r in roots], atol=1.e-10, rtol=0.)
    assert_allclose(c.T @ s @ c, np.eye(3), atol=1.e-10, rtol=0.)
    assert_allclose(h @ c, (s @ c)*out.energies, atol=1.e-10, rtol=0.)
    assert out.energies[0] <= min(np.diag(h)[:2])+1.e-11
    assert out.energies[1] >= max(np.diag(h)[:2])-1.e-11
    if name == 'lih':
        assert abs(s[0, 1]) > .005
        assert out.energies[0] < h[0, 0]-.0001
    pair = out.transition(0, 1)
    assert abs(pair.overlap) < 1.e-12
    interaction = out.state_interaction(z)
    assert interaction.metadata['spin_free_projection']
    assert abs(interaction.soc[2, 1]-out.transition(2, 1).one_body(
        1j*z, spin=True, ao_repr=True)) < 1.e-11
    return roots, out, z


@pytest.mark.parametrize('name, fitted, method', [
    ('lih', False, 'ddci3'),
    ('beh2', True, 'mrci'),
    ('water', False, 'ddci3'),
])
def test_five_state(name, fitted, method):
    roots, out, z = _check(name, fitted, method)
    if name == 'lih':
        with pytest.raises(ValueError, match='minimum overlap'):
            project(roots, overlap_tol=.99)
    # Interleave spin sectors and also change the common orbital frame.
    reverse = project([roots[1], roots[2], roots[0]])
    assert_allclose(reverse.spins, [0., 1., 0.])
    assert_allclose(reverse.energies, out.energies[[0, 2, 1]], atol=1.e-10, rtol=0.)
    assert_allclose(reverse.state_interaction(z).energies, out.state_interaction(z).energies,
                    atol=1.e-10, rtol=0.)
    # A change in the zero of energy must add a multiple of S, including
    # its off-diagonal entries.
    shifted = project([replace(r, e_ref=r.e_ref+.023) for r in roots])
    assert_allclose(shifted.hamiltonian, out.hamiltonian+.023*out.overlap, atol=1.e-10, rtol=0.)
    assert_allclose(shifted.energies, out.energies+.023, atol=1.e-10, rtol=0.)
    corrections = [.0003, -.0001, -.0002]
    corrected = out.state_interaction(z, shifts=corrections)
    assert_allclose(corrected.shifts, corrections)
    assert_allclose(corrected.soc, out.state_interaction(z).soc, atol=1.e-12)


def test_overlap_and_root_guards():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2)
    mc.fcisolver.nroots = 2
    mc.kernel()
    a, b = [fic_mrci(mc, root=i) for i in (0, 1)]
    p = project([a])
    assert_allclose(p.transition(0, 0).make_rdm1(), a.make_rdm1(), atol=1.e-12)
    with pytest.raises(ValueError, match='dependent'):
        project([a, a])
    with pytest.raises(ValueError, match='pure'):
        project([a, b])
    with pytest.raises(ValueError, match='one CI method'):
        project([a, replace(a, method='ddci3')])
    with pytest.raises(ValueError, match='converge'):
        project([replace(a, residual=.001)])
    with pytest.raises(ValueError, match='overlap_tol'):
        project([a], overlap_tol=0.)
    with pytest.raises(ValueError, match='out of range'):
        p.transition(0, -1)
    with pytest.raises(ValueError, match='out of range'):
        p.transition(1, 0)
    with pytest.raises(MemoryError, match='max_memory'):
        project([a], max_memory=1.e-5)
    with pytest.raises(ArithmeticError, match='diagonal energy'):
        project([replace(a, e_corr=a.e_corr+.02)])


def test_one_electron():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    a, b = [fic_mrci(mcscf.CASCI(mf, 1, ne).run()) for ne in ((1, 0), (0, 1))]
    out = project([a])
    assert_allclose(out.spins, [.5])
    assert_allclose(out.energies, [a.e_tot], atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='M = S'):
        project([b])


@pytest.mark.parametrize('name, fitted, method', [
    ('lih', False, 'mrci'),
    ('beh2', True, 'ddci3'),
])
def test_gpu(name, fitted, method):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    roots, _, _ = _check(name, fitted, method, 'gpu')
    assert all(isinstance(r._x, cp.ndarray) for r in roots)
