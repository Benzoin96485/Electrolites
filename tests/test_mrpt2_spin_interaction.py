"""One-body state interaction without an all-electron CI vector."""

from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks import fic_mrci_transitions as ci
from benchmarks.mrpt2_spin import OPTIONS, ORDERS, states
from benchmarks.mrpt2_spin_interaction import check
from electrolites import caspt2k_transitions as kt
from electrolites import mrpt2_spin as spin
from electrolites import mrpt2_transitions as pt
from electrolites._mrpt2_interaction import _Hamiltonian
from electrolites.fic_nevpt2_gpu import FICNEVPT2


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _compare(name, fit, model, backend='cpu'):
    roots, refs, z, so, errors = check(name, fit, model, backend, probe=True)
    assert np.max(errors) < 1.e-9, errors
    assert so.metadata['contracted_spin_tensors'] and not so.metadata['all_electron_vectors']
    assert so.metadata['density_order'] == 'full'
    assert so.labels == ((0, 0., 0.), (1, 1., 1.), (1, 1., 0.), (1, 1., -1.))
    a, b, t = roots
    kind = 'sc' if model == 'sc' else 'fic'
    if model == 'caspt2-k':
        reference = kt.state_interaction([a, t], z, shifts=so.shifts)
    else:
        reference = pt.state_interaction([a, t], z, kind=kind, shifts=so.shifts)
    assert_allclose(so.transition_dm, reference.transition_dm, atol=1.e-10, rtol=0.)
    assert_allclose(so.soc, reference.soc, atol=1.e-11, rtol=0.)
    assert_allclose(so.energies, reference.energies, atol=1.e-11, rtol=0.)
    field = [.4, -.27, .35]
    m = so.magnetic_response(298., field)
    r = reference.magnetic_response(298., field)
    assert_allclose(m.moment_mu_b, r.moment_mu_b, atol=1.e-10, rtol=0.)
    assert_allclose(m.susceptibility_cm3_mol, r.susceptibility_cm3_mol, atol=1.e-10, rtol=0.)
    a0, t0 = so.states
    assert_allclose([a0.energy, t0.energy], [refs[i].energy for i in (0, 2)], atol=1.e-10, rtol=0.)
    assert abs(a0.overlap(t0)) < 1.e-12
    with pytest.raises(NotImplementedError, match='one-body'):
        so.with_spin_spin()
    with pytest.raises(ValueError, match='table'):
        a0.overlap(reference.states[0])
    pair = spin.transition(a, b, kind=kind)
    if abs(pair.overlap) > 1.e-8:
        with pytest.raises(ValueError, match='orthogonal'):
            spin.state_interaction(roots, z, kind=kind)
    else:
        all_roots = spin.state_interaction(roots, z, kind=kind)
        g = all_roots.states[0].spin_blocks(all_roots.states[1])
        for key, block in g.items():
            assert_allclose(block, pair.spin_blocks()[key], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('name, fit, model', [
    ('lih', False, 'caspt2'), ('water', True, 'caspt2'),
    ('beh2', True, 'caspt2-k'), ('water', False, 'caspt2-k'),
    ('water', False, 'fic'), ('beh2', True, 'fic'),
    ('water', True, 'sc'), ('lih', False, 'sc'),
])
def test_field(name, fit, model):
    _compare(name, fit, model)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, model', [
    ('beh2', True, 'caspt2'), ('water', False, 'caspt2-k'),
    ('water', True, 'fic'), ('lih', False, 'sc'),
])
def test_gpu(name, fit, model):
    _compare(name, fit, model, 'gpu')


def test_density_orders():
    a, _, t = states('water', False, 'caspt2', 'cpu', OPTIONS['caspt2'])[0]
    z = np.random.default_rng(52).normal(size=(3, a.mol.nao, a.mol.nao))
    z = (z-z.swapaxes(1, 2))*1.e-4
    blocks = []
    for order in ORDERS:
        so = spin.state_interaction([t, a], z, order=order)
        block = so.soc[:3, 3:]
        assert_allclose(block, spin.somf_block(t, a, z, order=order), atol=1.e-12, rtol=0.)
        assert_allclose(np.diag(so.hamiltonian)+so.offset, [t.e_tot]*3+[a.e_tot], atol=1.e-10)
        assert so.metadata['density_order'] == order
        blocks.append(block)
    assert all(np.max(abs(x-y)) > 1.e-10 for x, y in zip(blocks, blocks[1:]))


def test_consistency_checks():
    a, b, t = states('beh2', False, 'caspt2', 'cpu', OPTIONS['caspt2'])[0]
    z = np.zeros((3, a.mol.nao, a.mol.nao))
    run = spin.state_interaction
    with pytest.raises(ValueError, match='at least'):
        run([], z)
    with pytest.raises(ValueError, match='orthogonal'):
        run([a, a], z)
    with pytest.raises(ValueError, match='shift'):
        run([a], z, shifts=[1., 2.])
    with pytest.raises(ValueError, match='antisymmetric'):
        run([a, t], np.ones_like(z))
    with pytest.raises(MemoryError, match='max_memory'):
        run([a, t], z, max_memory=1.e-5)
    bad = copy(t)
    bad.e_tot = np.nan
    with pytest.raises(ValueError, match='finite'):
        run([a, bad], z)
    bad = copy(t)
    bad.e_ref += .01
    with pytest.raises(ValueError, match='constant'):
        run([a, bad], z)
    bad = copy(t)
    bad.mo_coeff = bad.mo_coeff.copy()
    bad.mo_coeff[:, [0, 1]] = bad.mo_coeff[:, [1, 0]]
    with pytest.raises(ValueError, match='frozen'):
        run([a, bad], z)
    bad = copy(t)
    bad._data = copy(t._data)
    bad._data.tensors = dict(t._data.tensors, h1=t._data.tensors['h1']+.1)
    with pytest.raises(ValueError, match='Hamiltonian'):
        run([a, bad], z)
    bad._data.tensors = t._data.tensors
    bad._data.eri = t._data.eri.copy()
    bad._data.eri[-1, -1, -1, -1] += .01
    with pytest.raises(ValueError, match='repulsion'):
        run([a, bad], z)
    bad = copy(t)
    bad.shift = .05
    bad._transition_input = bad._transition_settings()
    with pytest.raises(ValueError, match='common PT2'):
        run([a, bad], z)


def test_comparison_independent_of_auxiliary_rotation():
    rng = np.random.default_rng(21)
    h = np.eye(12)
    x = rng.normal(size=(144, 9))
    y = x @ np.linalg.qr(rng.normal(size=(9, 9)))[0]
    a = _Hamiltonian(h, x, True)
    a.check(_Hamiltonian(h, y, True))
    a.check(_Hamiltonian(h, y@y.T, False))
    y[-1] += 1.e-3
    with pytest.raises(ValueError, match='repulsion'):
        a.check(_Hamiltonian(h, y, True))


def test_large_fitted_model():
    mol = gto.M(atom=ci.CASES['water'][0], basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend').run()
    roots = []
    for ne in ((2, 2), (3, 1)):
        mc = mcscf.CASCI(mf, 3, ne)
        mc.canonicalization = False
        mc.kernel(mf.mo_coeff)
        p = FICNEVPT2(mc, backend='cpu', nfrozen=1)
        p.h_class = 'store'
        p.kernel()
        roots.append(p)
    z = np.random.default_rng(77).normal(size=(3, mol.nao, mol.nao))
    z = (z-z.swapaxes(1, 2))*1.e-4
    with pytest.raises(MemoryError, match='max_memory'):
        pt.state_interaction(roots, z, max_memory=8.)
    so = spin.state_interaction(roots, z, max_memory=8.)
    assert np.max(abs(so.soc)) > 1.e-7
    assert all(p._data.eri is None for p in roots)
    assert_allclose(so.soc[:1, 1:], spin.somf_block(*roots, z), atol=1.e-12, rtol=0.)
