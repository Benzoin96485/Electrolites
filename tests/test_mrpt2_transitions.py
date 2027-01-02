"""Full CAS first-order transitions and SOC with CASPT2 and both NEVPT2 contractions."""

from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks.fic_mrci_transitions import references
from benchmarks.mrpt2_transitions import MODELS, check, solve
from electrolites.caspt2_gpu import CASPT2
from electrolites.caspt2k import CASPT2K
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_transitions import state_interaction, transition
from electrolites.nevpt2_density import density


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _check(name, fitted, model, index, backend='cpu'):
    options = MODELS[name][index] if model == 'caspt2' else {}
    roots, refs, so, z, errors = check(name, fitted, model, options, backend, probe=True)
    assert np.max(errors) < 1.e-9, errors
    a, b, t = roots
    kind = 'sc' if model == 'sc' else 'fic'
    label = 'caspt2' if model == 'caspt2' else kind+'-nevpt2'
    assert so.metadata['method'] == so.metadata['diagonal'] == label
    assert so.metadata['wavefunction_order'] == 1
    assert so.metadata['kind'] == kind
    if model == 'caspt2':
        for key in ('coupled', 'shift', 'imag_shift', 'ipea', 'ipea_basis'):
            assert so.metadata[key] == getattr(a, key)
    else:
        for pt in roots:
            d = density(pt, kind)
            auto = pt.transition(pt, kind=kind)
            assert_allclose(auto.dipole(), d.dipole(), atol=1.e-9, rtol=0.)
            assert_allclose(auto.spin_blocks(True)[[0, 1], [0, 1]], d.dm1s_ao,
                            atol=1.e-9, rtol=0.)
    assert max(abs(r.energy-r.rayleigh) for r in refs) > 1.e-5
    assert_allclose(np.diag(so.hamiltonian-so.soc)+so.offset,
                    np.repeat([refs[0].energy, refs[2].energy], [1, 3]), atol=1.e-10, rtol=0.)
    tr = a.transition(b, kind=kind)
    assert abs(np.trace(tr.make_rdm1())-tr.overlap*a.mol.nelectron) < 1.e-10
    assert_allclose(tr.spin_blocks(True),
                    transition(b, a, kind=kind).spin_blocks(True).transpose(1, 0, 3, 2),
                    atol=1.e-10, rtol=0.)
    assert_allclose(tr.dipole([.2, .5, -1.]), tr.dipole(), atol=1.e-10, rtol=0.)
    flip = t.transition(a, kind=kind)
    assert_allclose(flip.make_rdm1(), 0., atol=1.e-13)
    assert abs(flip.one_body(1j*z, ao_repr=True, spin=True)-so.soc[1, 0]) < 1.e-11
    assert abs(so.soc[1, 0]) > 1.e-7
    if name == 'water':
        assert abs(tr.overlap) < 1.e-10
        assert_allclose(state_interaction([a, b], z, kind=kind).soc, 0., atol=1.e-10)
    else:
        assert abs(tr.overlap) > 1.e-6
        with pytest.raises(ValueError, match='orthogonal'):
            state_interaction([a, b], z, kind=kind)
    if model == 'sc':
        assert abs(a.e_tot-a.e_tot_sc) > 1.e-9
        assert np.max(abs(tr.spin_blocks(True)-a.transition(b).spin_blocks(True))) > 1.e-7
        shifts = [0., a.e_tot_sc-t.e_tot_sc+.0005]
        shifted = state_interaction([a, t], z, kind='sc', shifts=shifts)
        assert_allclose(np.diag(shifted.hamiltonian-shifted.soc), [0., .0005, .0005, .0005],
                        atol=1.e-11)


@pytest.mark.parametrize('name, fitted, model, index', [
    ('lih', False, 'caspt2', 0), ('lih', True, 'caspt2', 1),
    ('beh2', True, 'caspt2', 1), ('water', False, 'caspt2', 1),
    ('beh2', False, 'fic', 0), ('water', True, 'fic', 0),
    ('lih', True, 'sc', 0), ('water', False, 'sc', 0),
])
def test_matrices(name, fitted, model, index):
    _check(name, fitted, model, index)


def test_refined_amplitudes():
    control = references('lih', False)[0]
    opt = dict(shift=.2, ipea=.25, imag_shift=.14)
    a = solve(control, 'caspt2', dict(opt, conv_tol=1.e-5))
    control.mc.ci *= -1.
    b = solve(control, 'caspt2', opt)
    assert abs(a.transition(b).overlap+1.) < 1.e-9
    assert_allclose(a.transition(b).make_rdm1(True), -b.transition(b).make_rdm1(True),
                    atol=1.e-9, rtol=0.)


def test_inputs():
    x, _, y = references('beh2', False)
    a, t = [solve(c, 'caspt2', dict(ipea=.25)) for c in (x, y)]
    p = solve(x, 'fic', {})
    z = np.zeros((3, x.mc.mol.nao, x.mc.mol.nao))
    with pytest.raises(ValueError, match='at least'):
        state_interaction([], z)
    with pytest.raises(ValueError, match='single-state'):
        a.transition(CASPT2K(x.mc))
    with pytest.raises(ValueError, match='same PT2'):
        a.transition(p)
    with pytest.raises(ValueError, match='kind'):
        p.transition(p, kind='pc')
    with pytest.raises(ValueError, match='requires FICNEVPT2'):
        a.transition(t, kind='sc')
    with pytest.raises(ValueError, match='converge'):
        a.transition(CASPT2(x.mc))
    with pytest.raises(ValueError, match='current settings'):
        moved = copy(a)
        moved.ipea_basis = 'canonical'
        moved.transition(t)
    with pytest.raises(ValueError, match='complete amplitudes'):
        bad = copy(p)
        bad._vt_sc = bad._vt_sc[:-1]
        p.transition(bad, kind='sc')
    with pytest.raises(ValueError, match='state-specific Fock'):
        a.transition(solve(y, 'caspt2', dict(fock_dm_ao=y.mc._scf.make_rdm1())))
    with pytest.raises(ValueError, match='store'):
        p.transition(solve(y, 'fic', dict(h_class='blocks')), kind='sc')
    with pytest.raises(ValueError, match='common PT2'):
        state_interaction([a, solve(y, 'caspt2', dict(ipea=.1))], z)
    with pytest.raises(ValueError, match='common PT2'):
        state_interaction([p, solve(y, 'sc', dict(sc_thresh=1.e-8))], z, kind='sc')
    with pytest.raises(ValueError, match='spin-free Hamiltonian'):
        changed = copy(t)
        changed.e_ref += .01
        state_interaction([a, changed], z)
    with pytest.raises(MemoryError, match='max_memory'):
        a.transition(t, max_memory=1.e-5)


@pytest.mark.parametrize('cls, kind', [(CASPT2, 'fic'), (FICNEVPT2, 'fic'), (FICNEVPT2, 'sc')])
def test_no_external_orbitals(cls, kind):
    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run()
    a, b = [cls(mcscf.CASCI(mf, 1, ne).run()) for ne in ((1, 0), (0, 1))]
    for pt in (a, b):
        pt.backend, pt.coupled = 'cpu', False
        pt.kernel()
    assert_allclose(a.transition(b, kind=kind).spin_density()[:, 0, 0], [.5, -.5j, 0.])
    with pytest.raises(ValueError, match='M = S'):
        state_interaction([b], np.zeros((3, 1, 1)), kind=kind)


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted, model, index', [
    ('beh2', True, 'caspt2', 1), ('water', False, 'caspt2', 1),
    ('water', True, 'fic', 0), ('beh2', False, 'sc', 0),
])
def test_gpu(name, fitted, model, index):
    _check(name, fitted, model, index, backend='gpu')
