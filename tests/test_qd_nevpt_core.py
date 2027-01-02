"""Frozen-space selection, full-electron projections and transition elements."""

from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import qd_nevpt_bloch as native
from benchmarks.qd_nevpt_core import CASES, check
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.mrpt2_transitions import state_interaction
from electrolites.nevpt2_density import density


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _reference():
    name = 'ch2-small-fc'
    return native.reference(name, native.archived(name))


@pytest.mark.parametrize('name', CASES)
def test_matching_orca(name):
    obj, sine, errors, orca = check(name, 'sc')
    assert 1.e-5 < sine < .001
    assert min(p.frozen_gap for p in obj.pts) > 10.
    assert len(errors) == 11 and max(errors) < 1.e-10
    assert max(orca[2:4]) < 5.01e-7  # six decimal places
    assert max(*orca[:2], *orca[4:]) < 2.e-10
    fixed = QDNEVPT2(obj.mc, nfrozen=1, backend='cpu')
    fixed.kernel()
    assert all(p.core_orbitals == 'fixed' and p.frozen_gap is None for p in fixed.pts)
    assert np.max(abs(fixed.e_single-obj.e_single)) > 1.e-7
    assert np.max(abs(fixed.b-obj.b)) > 1.e-7
    np.testing.assert_array_equal(fixed.pts[0].mo_coeff[:, 0], obj.mc.mo_coeff[:, 0])


@pytest.mark.parametrize('name, kind, fit, blocks, nf', [
    ('water-fc', 'fic', False, False, 1),
    ('ch2-alt-fc', 'sc', True, False, 1),
    ('ch2-small-fc', 'fic', True, False, 2),
    ('water-fc', 'sc', True, True, 2),
    ('ch2-alt-fc', 'fic', False, True, 1),
])
def test_common_all_electron_frame(name, kind, fit, blocks, nf):
    obj, sine, errors, _ = check(name, kind, fitted=fit, blocks=blocks, nfrozen=nf)
    assert sine > 1.e-6
    assert len(errors) == (7 if blocks else 11)
    assert max(errors) < 1.e-10, errors
    if not blocks:
        # Raw transition elements are well defined in the full frame.
        # A reduced-space spin Hamiltonian needs a single frozen projector.
        z = np.zeros((3, obj.mol.nao, obj.mol.nao))
        with pytest.raises(ValueError, match='common frozen'):
            state_interaction(obj.pts, z, kind=kind)


@pytest.mark.parametrize('kind', ['sc', 'fic'])
def test_invariance_to_rotating_across_freeze_boundary(kind):
    mc = _reference()
    c = mc.mo_coeff.copy()
    opts = dict(nfrozen=1, core_orbitals='state', contraction=kind, backend='cpu')
    original = QDNEVPT2(mc, **opts)
    original.kernel()
    np.testing.assert_array_equal(mc.mo_coeff, c)
    rotated = copy(mc)
    a = .12
    rotated.mo_coeff = c.copy()
    rotated.mo_coeff[:, :2] = c[:, :2] @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    rotated.ci = [-mc.ci[0], mc.ci[1]]
    new = QDNEVPT2(rotated, states=[1, 0], **opts)
    new.kernel()
    gauge = np.outer([1., -1.], [1., -1.])
    assert_allclose(new.b, original.b[::-1, ::-1]*gauge, atol=1.e-11, rtol=0.)
    assert_allclose(new.e_tot, original.e_tot, atol=1.e-11, rtol=0.)
    first = original.pts[0].transition(original.pts[1], kind=kind)
    second = new.pts[1].transition(new.pts[0], kind=kind)
    assert_allclose(first.spin_blocks(True), -second.spin_blocks(True), atol=1.e-10, rtol=0.)
    assert_allclose(first.overlap, -second.overlap, atol=1.e-10, rtol=0.)
    assert_allclose(first.dipole(), -second.dipole(), atol=1.e-10, rtol=0.)


def test_single_state_selection_and_boundaries():
    mc = _reference()
    for nf in (0, 1, mc.ncore):
        p = FICNEVPT2(mc, root=1, nfrozen=nf, core_orbitals='state', backend='cpu')
        p.kernel()
        q = FICNEVPT2(mc, root=1, nfrozen=nf, backend='cpu')
        q.kernel()
        if nf == 1:
            assert p.frozen_gap > 10.
            assert abs(p.e_tot-q.e_tot) > 1.e-8
            p.core_orbitals = 'fixed'
            with pytest.raises(ValueError, match='current settings'):
                p.transition(q)
            with pytest.raises(ValueError, match='current settings'):
                density(p)
        else:
            assert p.frozen_gap is None
            assert_allclose(p.mo_coeff, q.mo_coeff, atol=1.e-13)
            assert_allclose([p.e_tot, p.e_tot_sc], [q.e_tot, q.e_tot_sc], atol=1.e-12)


def test_reject_ambiguous_projectors(monkeypatch):
    mc = _reference()
    qd = QDNEVPT2(mc, nfrozen=1, fock_dm_ao=np.eye(mc.mol.nao), backend='cpu')
    assert qd.core_orbitals == 'fixed'
    qd.core_orbitals = 'state'
    with pytest.raises(ValueError, match='state-specific Fock'):
        qd.kernel()
    p = FICNEVPT2(mc, nfrozen=1, core_orbitals='average', backend='cpu')
    with pytest.raises(ValueError, match='core_orbitals'):
        p.kernel()
    p.core_orbitals = 'state'
    p.fock_dm_ao = np.eye(mc.mol.nao)
    with pytest.raises(ValueError, match='state-specific Fock'):
        p.kernel()
    p.fock_dm_ao = None
    f = np.diag([0., 9.e-6, .2, .3, .4, .5, .6])
    monkeypatch.setattr(p, '_fock', lambda *args: (f, f))
    with pytest.raises(ValueError, match='inactive Fock gap'):
        p.kernel()
    assert not p.converged

    class Approximate(FICNEVPT2):
        pass

    with pytest.raises(ValueError, match='full CAS'):
        Approximate(mc, nfrozen=1, core_orbitals='state', backend='cpu').kernel()


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('kind, fit, blocks', [
    ('sc', False, False), ('fic', True, False), ('sc', True, True), ('fic', False, True)
])
def test_gpu_core(kind, fit, blocks):
    _, sine, errors, _ = check('ch2-small-fc', kind, fitted=fit, blocks=blocks, backend='gpu')
    assert sine > 1.e-5
    assert max(errors) < 1.e-9, errors
