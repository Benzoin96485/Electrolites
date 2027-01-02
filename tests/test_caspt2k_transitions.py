"""Raw and SOC matrix elements of reference-plus-first-order CASPT2-K states."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks.caspt2k_response import solve
from benchmarks.caspt2k_transitions import MODELS, check
from benchmarks.fic_nevpt_transitions import references
from electrolites.caspt2k import CASPT2K
from electrolites.caspt2k_transitions import state_interaction


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _check(name, fitted, index, backend='cpu'):
    model = MODELS[name][index]
    roots, refs, so, z, errors = check(name, fitted, model, backend, probe=True)
    assert np.max(errors) < 1.e-9, errors
    a, b, t = roots
    assert so.metadata['diagonal'] == 'caspt2k'
    assert so.metadata['wavefunction_order'] == 1
    for key in ('coupled', 'shift', 'imag_shift', 'active_basis', 'treg'):
        assert so.metadata[key] == getattr(a, key)
    assert abs(a.e_tot-refs[0].rayleigh) > 1.e-8
    assert_allclose(np.diag(so.hamiltonian-so.soc)+so.offset,
                    [a.e_tot, t.e_tot, t.e_tot, t.e_tot], atol=1.e-11, rtol=0.)
    for pt in roots:
        auto = pt.transition(pt)
        p = pt.fixed_reference_properties(fixed_space=True)
        assert abs(auto.overlap-1.) < 1.e-10
        assert_allclose(auto.make_rdm1(True), p.make_rdm1(True, kind='expectation'),
                        atol=1.e-9, rtol=0.)
        assert_allclose(auto.dipole(), p.dipole(kind='expectation'), atol=1.e-9, rtol=0.)
    tr = a.transition(b)
    assert abs(np.trace(tr.make_rdm1())-tr.overlap*a.mol.nelectron) < 1.e-10
    assert_allclose(tr.spin_blocks(True), b.transition(a).spin_blocks(True).transpose(1, 0, 3, 2),
                    atol=1.e-10, rtol=0.)
    assert_allclose(tr.dipole([.2, .7, -1.]), tr.dipole(), atol=1.e-10, rtol=0.)
    st = t.transition(a)
    assert_allclose(st.make_rdm1(), 0., atol=1.e-13)
    assert abs(st.one_body(1j*z, ao_repr=True, spin=True)-so.soc[1, 0]) < 1.e-11
    assert abs(so.soc[1, 0]) > 1.e-7
    if name == 'water':
        assert abs(tr.overlap) < 1.e-10
        assert_allclose(state_interaction([a, b], z).soc, 0., atol=1.e-10)
    else:
        assert abs(tr.overlap) > 1.e-6
        with pytest.raises(ValueError, match='orthogonal'):
            state_interaction([a, b], z)
    return roots, z


@pytest.mark.parametrize('name, fitted, index', [
    ('lih', False, 0), ('beh2', True, 1), ('water', False, 0), ('water', True, 1),
])
def test_matrices(name, fitted, index):
    (a, _, t), z = _check(name, fitted, index)
    change = np.array([0., a.e_tot-t.e_tot+.0003])
    so = state_interaction([a, t], z, shifts=change)
    assert_allclose(so.shifts, change, atol=1.e-12, rtol=0.)
    assert_allclose(np.diag(so.hamiltonian-so.soc), [0., .0003, .0003, .0003], atol=1.e-12)
    assert so.metadata['shift'] == a.shift


def test_natural_and_loose_solver():
    _, mc, _, _ = references('lih', False, False)[0]
    a = solve(mc, active_basis='natural', shift=.2, imag_shift=.1, conv_tol=1.e-6)
    p = a.fixed_reference_properties(fixed_space=True)
    assert_allclose(a.transition(a).make_rdm1(), p.make_rdm1(kind='expectation'),
                    atol=1.e-9, rtol=0.)
    mc.ci *= -1.
    b = solve(mc, active_basis='natural', shift=.2, imag_shift=.1)
    assert abs(a.transition(b).overlap+1.) < 1.e-9
    assert_allclose(a.transition(b).make_rdm1(True), -p.make_rdm1(True, kind='expectation'),
                    atol=1.e-9, rtol=0.)


def test_guarded_inputs():
    _, mc, _, _ = references('beh2', False, True)[0]
    a, b = [solve(mc, root=i, shift=.15, nfrozen=1) for i in (0, 2)]
    z = np.zeros((3, mc.mol.nao, mc.mol.nao))
    with pytest.raises(ValueError, match='at least'):
        state_interaction([], z)
    with pytest.raises(ValueError, match='CASPT2-K'):
        a.transition(None)
    with pytest.raises(ValueError, match='converge'):
        a.transition(CASPT2K(mc))
    with pytest.raises(ValueError, match='antisymmetric'):
        state_interaction([a], z+1.)
    with pytest.raises(ValueError, match='current settings'):
        moved = copy(a)
        moved.shift += .01
        moved.transition(b)
    with pytest.raises(ValueError, match='store'):
        a.transition(solve(mc, h_class='blocks', nfrozen=1))
    with pytest.raises(ValueError, match='common CASPT2-K model'):
        state_interaction([a, solve(mc, root=2, shift=.1, nfrozen=1)], z)
    with pytest.raises(ValueError, match='common frozen'):
        state_interaction([a, solve(mc, root=2, shift=.15)], z)
    with pytest.raises(ValueError, match='spin-free Hamiltonian'):
        changed = copy(b)
        changed.e_ref += .01
        state_interaction([a, changed], z)
    with pytest.raises(ValueError, match='orthonormal'):
        changed = copy(b)
        changed.mo_coeff = 1.01*b.mo_coeff
        a.transition(changed)
    with pytest.raises(ValueError, match='positive'):
        a.transition(b, max_memory=0.)
    with pytest.raises(MemoryError, match='max_memory'):
        a.transition(b, max_memory=1.e-5)


def test_one_electron():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    a, b = [solve(mcscf.CASCI(mf, 1, ne).run(), coupled=False) for ne in ((1, 0), (0, 1))]
    assert_allclose(a.transition(b).spin_density()[:, 0, 0], [.5, -.5j, 0.], atol=1.e-12)
    with pytest.raises(ValueError, match='M = S'):
        state_interaction([b], np.zeros((3, 1, 1)))


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted, index', [('beh2', True, 1), ('water', False, 0)])
def test_gpu(name, fitted, index):
    _check(name, fitted, index, backend='gpu')
