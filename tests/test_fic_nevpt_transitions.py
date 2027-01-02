"""Spin-resolved transitions between normalized truncated FIC-NEVPT vectors."""
from copy import copy
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf
from pyscf.data import nist

from benchmarks.fic_nevpt_transitions import MODELS, check, references
from electrolites.fic_mrci_transitions import state_interaction as ci_interaction
from electrolites.fic_nevpt import fic_nevpt
from electrolites.fic_nevpt_transitions import state_interaction


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _check(name, fitted, index, backend='cpu'):
    model = MODELS[name][index]
    order, norm, shared = model
    roots, refs, so, z, errors = check(name, fitted, model, backend=backend, probe=True)
    assert max(errors) < 1.e-9
    a, b, t = roots
    assert so.metadata['order'] == order
    assert so.metadata['wavefunction_order'] == a.wavefunction_order == order//2
    assert so.metadata['renormalize'] == norm
    assert so.metadata['external_fock'] == ('shared-diagonal' if shared else 'state')
    assert so.metadata['diagonal'] == 'energy-series'
    assert abs(a.e_tot-refs[0].rayleigh) > 1.e-9
    energies = np.diag(so.hamiltonian-so.soc)+so.offset
    assert_allclose(energies, [a.e_tot, t.e_tot, t.e_tot, t.e_tot], atol=1.e-11, rtol=0.)
    for r in roots:
        same = r.transition(r)
        assert abs(same.overlap-1.) < 1.e-10
        assert_allclose(same.make_rdm1(True), r.make_rdm1(True), atol=1.e-10, rtol=0.)
    tr = a.transition(b)
    assert_allclose(tr.spin_blocks(True), b.transition(a).spin_blocks(True).transpose(1, 0, 3, 2),
                    atol=1.e-10, rtol=0.)
    assert_allclose(tr.dipole([1., -.2, .7]), tr.dipole(), atol=1.e-10, rtol=0.)
    assert abs(np.trace(tr.make_rdm1())-tr.overlap*a._mol.nelectron) < 1.e-10
    cross = t.transition(a)
    assert_allclose(cross.make_rdm1(), 0., atol=1.e-13)
    assert abs(cross.one_body(1j*z, ao_repr=True, spin=True)-so.soc[1, 0]) < 1.e-11
    assert abs(so.soc[1, 0]) > 1.e-7
    if name == 'water':
        assert abs(tr.overlap) < 1.e-10
        assert_allclose(state_interaction([a, b], z).soc, 0., atol=1.e-10)
    else:
        assert abs(tr.overlap) > 1.e-6
        with pytest.raises(ValueError, match='orthogonal'):
            state_interaction([a, b], z)
    return a, b, t, z


@pytest.mark.parametrize('name, fitted, index', [
    ('lih', False, 0), ('beh2', True, 1), ('water', False, 0), ('water', True, 1),
])
def test_determinant_spectrum(name, fitted, index):
    a, _, t, z = _check(name, fitted, index)
    shifts = np.array([0., a.e_tot-t.e_tot+.0003])
    so = state_interaction([a, t], z, shifts=shifts)
    assert_allclose(so.shifts, shifts, atol=1.e-12)
    assert_allclose(np.diag(so.hamiltonian-so.soc), [0., .0003, .0003, .0003], atol=1.e-12)


def test_order_versus_wavefunction():
    _, mc, i, _ = references('lih', False, False)[0]
    a, b = [fic_nevpt(mc, order=m, root=i) for m in (2, 3)]
    assert abs(a.e_tot-b.e_tot) > 1.e-6
    assert abs(a.transition(b).overlap-1.) < 1.e-10
    assert_allclose(a.transition(b).make_rdm1(True), a.make_rdm1(True), atol=1.e-11)
    mc.ci *= -1.
    c = fic_nevpt(mc, order=3, root=i)
    assert abs(a.transition(c).overlap+1.) < 1.e-10
    assert_allclose(a.transition(c).make_rdm1(True), -a.make_rdm1(True), atol=1.e-11)


def test_input_checks():
    _, mc, _, _ = references('beh2', False, True)[0]
    opts = dict(order=3, nfrozen=1, external_fock='shared-diagonal')
    a, b = [fic_nevpt(mc, root=i, **opts) for i in (0, 2)]
    z = np.zeros((3, mc.mol.nao, mc.mol.nao))
    with pytest.raises(ValueError, match='at least'):
        state_interaction([], z)
    with pytest.raises(ValueError, match='antisymmetric'):
        state_interaction([a], z+1.)
    with pytest.raises(ValueError, match='FIC-MRCI'):
        ci_interaction([a], z)
    with pytest.raises(ValueError, match='FIC-NEVPT'):
        a.transition(None)
    with pytest.raises(ValueError, match='finite'):
        a.transition(replace(b, c0=0.))
    with pytest.raises(MemoryError, match='max_memory'):
        a.transition(b, max_memory=1.e-6)
    with pytest.raises(ValueError, match='common FIC-NEVPT'):
        state_interaction([a, replace(b, renormalize=True)], z)
    with pytest.raises(ValueError, match='common FIC-NEVPT'):
        state_interaction([a, replace(b, _shared=None)], z)
    with pytest.raises(ValueError, match='spin-free Hamiltonian'):
        state_interaction([a, replace(b, e_ref=b.e_ref+.01)], z)
    other = copy(b._shared)
    other.weights = np.ones(3)/3.
    with pytest.raises(ValueError, match='common state weights'):
        state_interaction([a, replace(b, _shared=other)], z)
    other = copy(b._shared)
    other.eigenvalues = dict(other.eigenvalues, virtual=other.eigenvalues['virtual']+.03)
    with pytest.raises(ValueError, match='common virtual axes'):
        state_interaction([a, replace(b, _shared=other)], z)


def test_one_electron():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    a, b = [fic_nevpt(mcscf.CASCI(mf, 1, ne).run()) for ne in ((1, 0), (0, 1))]
    assert_allclose(a.transition(b).spin_density()[:, 0, 0], [.5, -.5j, 0.], atol=1.e-12)
    z = np.zeros((3, 1, 1))
    so = state_interaction([a], z)
    assert_allclose(so.zeeman(), nist.G_ELECTRON*so.spin, atol=1.e-12)
    with pytest.raises(ValueError, match='M = S'):
        state_interaction([b], z)


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted, index', [('beh2', True, 1), ('water', False, 0)])
def test_gpu(name, fitted, index):
    _check(name, fitted, index, backend='gpu')
