"""All-electron transition blocks and coupling of FIC-CI eigenstates."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf
from pyscf.data import nist

from benchmarks.fic_mrci_transitions import _state, check, references, soc_test
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_mrci_transitions import state_interaction


def _check(name, fitted, method, backend='cpu'):
    inputs = references(name, fitted)
    roots, z, errors = check(inputs, method, backend, probe=True)
    assert max(errors) < 1.e-8, errors
    a, b, t = roots
    pair = a.transition(b)
    reverse = b.transition(a)
    if name != 'water':
        assert abs(pair.overlap) > 1.e-6
    assert_allclose(pair.spin_blocks(True), reverse.spin_blocks(True).transpose(1, 0, 3, 2),
                    atol=1.e-10, rtol=0.)
    assert_allclose(pair.dipole(), reverse.dipole(), atol=1.e-10, rtol=0.)
    # The neutral molecule's total transition dipole is independent of
    # origin even for two states with nonzero overlap.
    assert_allclose(pair.dipole([1., -.2, .7]), pair.dipole(), atol=1.e-10, rtol=0.)
    for r in roots:
        s = r.transition(r)
        assert abs(s.overlap-1.) < 1.e-10
        assert_allclose(s.make_rdm1(True), r.make_rdm1(True), atol=1.e-10, rtol=0.)
    cross = t.transition(a)
    assert (cross.bra_ms, cross.ket_ms, cross.overlap) == (1., 0., 0.)
    assert_allclose(cross.make_rdm1(), 0., atol=1.e-13)
    so = state_interaction([a, t], z)
    direct = cross.one_body(1j*z, ao_repr=True, spin=True)
    assert abs(direct) > 1.e-7
    assert abs(so.soc[1, 0]-direct) < 1.e-11
    if name == 'water':
        assert abs(pair.overlap) < 1.e-10
        neutral = state_interaction([a, b], z)
        assert_allclose(neutral.soc, 0., atol=1.e-12)
    else:
        with pytest.raises(ValueError, match='orthogonal'):
            state_interaction([a, b], z)
    return inputs, roots, z


@pytest.mark.parametrize('name, fitted, method', [
    ('lih', False, 'mrci'),
    ('beh2', True, 'ddci3'),
    ('water', False, 'ddci3'),
])
def test_full_space(name, fitted, method):
    controls, (s, _, t), z = _check(name, fitted, method)
    mf = controls[0].mc._scf
    # Deliberately shift the triplet close to the singlet to condition the
    # finite-field spectral test. The spin-free wavefunctions stay fixed.
    shifts = np.array([0., s.e_tot-t.e_tot+.0003])
    a, b = [_state(controls[k], method)[1] for k in (0, 2)]
    mixed, errors = soc_test(mf, a, b, [s, t], z, shifts)
    assert max(errors) < 1.e-8
    assert_allclose(mixed.shifts, shifts, atol=1.e-12)


def test_phase_and_consistency():
    c = references('lih', False)
    a = c[0].solve('mrci')
    b = c[1].solve('mrci')
    tr = a.transition(b)
    c[1].mc.ci[1][:] *= -1.
    other = c[1].solve('mrci')
    minus = a.transition(other)
    assert abs(tr.overlap+minus.overlap) < 1.e-10
    assert_allclose(tr.make_rdm1(True), -minus.make_rdm1(True), atol=1.e-10, rtol=0.)
    z = np.zeros((3, a._mol.nao, a._mol.nao))
    with pytest.raises(ValueError, match='spin-free Hamiltonian'):
        state_interaction([a, replace(b, e_ref=b.e_ref+.01)], z)
    with pytest.raises(ValueError, match='one CI method'):
        state_interaction([a, replace(b, method='ddci3')], z)
    with pytest.raises(ValueError, match='converge'):
        a.transition(replace(b, converged=False))
    with pytest.raises(ValueError, match='orthonormal'):
        a.transition(replace(b, mo_coeff=b.mo_coeff*1.1))
    with pytest.raises(ValueError, match='geometry'):
        moved = b._mol.set_geom_(b._mol.atom_coords()+.01, unit='Bohr', inplace=False)
        a.transition(replace(b, _mol=moved))
    with pytest.raises(ValueError, match='finite'):
        tr.one_body(np.ones((2, 2)))
    with pytest.raises(ValueError, match='origin'):
        tr.dipole([1., 0.])
    with pytest.raises(ValueError, match='positive'):
        a.transition(b, max_memory=-1.)
    with pytest.raises(MemoryError, match='max_memory'):
        a.transition(b, max_memory=.0001)


def test_one_electron_spin_flip():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    alpha, beta = [fic_mrci(mcscf.CASCI(mf, 1, ne).run()) for ne in ((1, 0), (0, 1))]
    flip = alpha.transition(beta)
    assert_allclose(flip.spin_density()[:, 0, 0], [.5, -.5j, 0.], atol=1.e-12)
    assert_allclose(beta.transition(alpha).spin_density(), flip.spin_density().conj(), atol=1.e-12)
    z = np.zeros((3, 1, 1))
    so = state_interaction([alpha], z)
    assert_allclose(so.zeeman(), nist.G_ELECTRON*so.spin, atol=1.e-12)
    with pytest.raises(ValueError, match='M = S'):
        state_interaction([beta], z)
    with pytest.raises(ValueError, match='antisymmetric'):
        state_interaction([alpha], z+1.)
    with pytest.raises(ValueError, match='at least'):
        state_interaction([], z)


def test_same_ms_different_spin():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 2, 2)
    mc.fcisolver.nroots = 2
    mc.kernel()
    a, b = [fic_mrci(mc, root=i) for i in (0, 1)]
    tr = a.transition(b)
    assert_allclose(tr.make_rdm1(), 0., atol=1.e-12)
    assert np.linalg.norm(tr.spin_density()[2]) > .1
    with pytest.raises(ValueError, match='pure'):
        state_interaction([a, b], np.zeros((3, 2, 2)))
    for method in ('aqcc', 'acpf', 'cepa0'):
        with pytest.raises(ValueError, match='MRCI'):
            a.transition(fic_mrci(mc, method))


@pytest.mark.parametrize('name, fitted, method', [
    ('lih', False, 'ddci3'),
    ('beh2', True, 'mrci'),
])
def test_gpu(name, fitted, method):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    _, roots, _ = _check(name, fitted, method, 'gpu')
    assert all(isinstance(r._x, cp.ndarray) for r in roots)
