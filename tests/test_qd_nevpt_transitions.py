"""QD-NEVPT2 normalized states, signed transition densities and order truncations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf

from benchmarks import qd_nevpt_bloch as native
from benchmarks.qd_nevpt_transitions import ORDERS, check, orca
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.nevpt2_density import density
from electrolites.qd_nevpt_density import state_densities


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _reference(name='h4'):
    return native.reference(name, native.archived(name))


@pytest.mark.parametrize('name, kind, fitted, mode', [
    ('h4', 'sc', False, 'fixed'), ('beh2', 'fic', False, 'fixed'),
    ('ch2-alt-fc', 'sc', True, 'state'), ('ch2-alt', 'fic', True, 'fixed'),
    ('water-fc', 'fic', False, 'state'), ('ch2-small-fc', 'fic', True, 'fixed'),
])
def test_signed_all_electron_transitions(name, kind, fitted, mode):
    pt, out, errors = check(name, kind, fitted=fitted, core_orbitals=mode)
    assert errors.max() < 1.e-10, errors
    assert out['reference'].gram is None
    assert out['full'].order == 'full'
    m = len(pt.pts)
    for order, d in out.items():
        if order != 'reference':
            assert_allclose(d.gram, out['full'].gram, atol=1.e-12)
        assert_allclose(d.dm1, d.dm1.transpose(1, 0, 3, 2), atol=1.e-12, rtol=0.)
        assert_allclose(d.dm1.trace(axis1=2, axis2=3), np.eye(m)*pt.mol.nelectron,
                        atol=1.e-10, rtol=0.)
        assert_allclose(d.dipole([4., -.7, 1.]), d.dipole(), atol=2.e-10, rtol=0.)
        for i in range(m):
            w, c = d.natural_orbitals(i)
            assert_allclose((c*w) @ c.T, d.dm1_ao[i, i], atol=1.e-11, rtol=0.)
            if order in ('reference', 'full'):
                assert w.min() >= -1.e-10 and w.max() <= 2.+1.e-10
    c = pt.pts[0].mo_coeff
    op = 1j*np.random.default_rng(29).normal(size=(2, 3, len(c), len(c)))
    ref = np.einsum('abpq,ijqp->ijab', op, out['full'].dm1_ao)
    assert_allclose(out['full'].one_body(op, ao_repr=True), ref, atol=1.e-11)
    assert_allclose(out['full'].one_body(c.T @ op @ c), ref, atol=1.e-11)
    assert np.max(abs(out['full'].dm1-out['expanded'].dm1)) > 1.e-7
    if name == 'beh2':
        g = out['full'].gram
        assert abs(g[0, 2]) > .02
        # Individual normalization would leave a nonzero overlap.
        tr = pt.pts[0].transition(pt.pts[2], kind=kind)
        assert abs(tr.overlap) > .01
        assert_allclose(tr.overlap, g[0, 2]/np.sqrt((1+g[0, 0])*(1+g[2, 2])), atol=1.e-10)
        assert abs(out['full'].dm1[0, 2].trace()) < 1.e-10


@pytest.mark.parametrize('k', [4, 5, 7])
def test_reference_populations(k):
    errors = orca(k)
    assert max(errors[:2]) < 1.e-9
    assert errors[3] < 3.e-8
    assert max(errors[2], errors[4]) < 5.1e-6


@pytest.mark.parametrize('kind', ['fic', 'sc'])
def test_reduction_to_single_state(kind):
    q = QDNEVPT2(_reference('water-fc'), states=[1], contraction=kind, backend='cpu',
                 core_orbitals='state', nfrozen=1)
    q.kernel()
    for order, level, normalization in [('first', 'first', 'exact'),
                                         ('expanded', 'full', 'expanded'),
                                         ('full', 'full', 'exact')]:
        d = q.state_densities(order)
        ref = density(q.pts[0], kind=kind, order=level, normalization=normalization)
        assert_allclose(d.dm1_ao[0, 0], ref.dm1_ao, atol=1.e-10, rtol=0.)
        assert_allclose(d.gram[0, 0], ref.norm, atol=1.e-10, rtol=0.)


def test_all_triplet_roots_from_mixed_spin_reference():
    mol = gto.M(atom='O 0 0 0; H 0 .77 .59; H .13 -.74 .6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    singlet, triplet = fci.direct_spin0.FCISolver(mol), fci.direct_spin1.FCISolver(mol)
    triplet.nroots, singlet.spin, triplet.spin = 2, 0, 2
    singlet.conv_tol = triplet.conv_tol = 1.e-14
    mix = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, 3, 4), [singlet, triplet], [.5, .3, .2])
    plain = mcscf.CASCI(mf, 3, (3, 1))
    plain.fcisolver.nroots, plain.fcisolver.conv_tol = 2, 1.e-14
    solved = []
    for mc, states, active in [(mix, [2, 1], True), (plain, [0, 1], False)]:
        mc.canonicalization = False
        mc.kernel(mf.mo_coeff)
        q = QDNEVPT2(mc, states=states, backend='cpu', canonical_active=active,
                     core_orbitals='state', nfrozen=1)
        q.kernel()
        assert q.nelecas == (3, 1)
        solved.append(q)
    for order in ORDERS:
        a, b = (q.state_densities(order) for q in solved)
        phase = np.array([1., np.sign(np.vdot(a.dm1_ao[0, 1], b.dm1_ao[0, 1]))])
        assert_allclose(a.dm1_ao, b.dm1_ao*np.outer(phase, phase)[:, :, None, None],
                        atol=1.e-9, rtol=0.)


def test_invalid_inputs_and_streamed_h():
    with pytest.raises(TypeError, match='full CAS'):
        state_densities(None)
    mc = _reference()
    q = QDNEVPT2(mc, backend='cpu', h_class='blocks', h_block_size=1)
    with pytest.raises(ValueError, match='solve'):
        q.state_densities()
    q.kernel()
    d = q.state_densities()
    with pytest.raises(ValueError, match='order'):
        q.state_densities('bloch')
    for order in ORDERS[1:]:
        with pytest.raises(ValueError, match='store'):
            q.state_densities(order)
    for limit in [0., np.inf, np.nan, -2., True]:
        with pytest.raises(ValueError, match='max_memory'):
            q.state_densities(max_memory=limit)
    with pytest.raises(MemoryError, match='workspace'):
        q.state_densities(max_memory=1.e-9)
    with pytest.raises(ValueError, match='integrals|operators'):
        d.one_body(np.eye(2))
    with pytest.raises(ValueError, match='state'):
        d.natural_orbitals(-1)
    q.contraction = 'fic'
    with pytest.raises(ValueError, match='contraction'):
        q.state_densities()
    q.contraction, q.states = 'sc', [1, 0]
    with pytest.raises(ValueError, match='roots'):
        q.state_densities()
    q.states = None
    q.pts[1].sc_thresh = .01
    with pytest.raises(ValueError, match='settings'):
        q.state_densities()


def test_bad_metric_and_frame():
    q = QDNEVPT2(_reference(), backend='cpu', canonical_active=False)
    q.kernel()
    q.si *= 2.
    with pytest.raises(ValueError, match='Hermitian'):
        q.state_densities()
    q.si /= 2.
    v = q.pts[1].mo_coeff
    v[:, [0, 1]] = v[:, [1, 0]]
    with pytest.raises(ValueError, match='spaces'):
        q.state_densities()
    v[:, [0, 1]] = v[:, [1, 0]]
    q.pts[1].ci = q.pts[0].ci
    with pytest.raises(ValueError, match='orthonormal'):
        q.state_densities()


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, kind, fit', [
    ('ch2-small-fc', 'sc', False), ('water-fc', 'fic', True),
    ('beh2', 'fic', False), ('h4', 'sc', True),
])
def test_gpu(name, kind, fit):
    _, _, errors = check(name, kind, fitted=fit, backend='gpu')
    assert errors.max() < 1.e-9, errors
