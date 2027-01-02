"""FIC-NEVPT operators from active strings and finite-coupling controls."""

from copy import copy
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.fic_nevpt_transitions import MODELS, check, references
from electrolites import fic_mrci_spin as ci
from electrolites import fic_nevpt_spin as spin
from electrolites import fic_nevpt_transitions as det
from electrolites.fic_nevpt import fic_nevpt


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _compare(name, fitted, index, backend):
    model = MODELS[name][index]
    order, norm, shared = model
    roots, refs, so, z, errors = check(name, fitted, model, backend, True, contracted=True)
    assert np.max(errors) < 1.e-9, errors
    a, b, t = roots
    assert so.metadata['contracted_spin_tensors']
    assert not so.metadata['all_electron_vectors']
    assert so.metadata['order'] == order
    assert so.metadata['wavefunction_order'] == order//2
    assert so.metadata['diagonal'] == 'energy-series'
    assert so.metadata['renormalize'] == norm
    assert so.metadata['external_fock'] == ('shared-diagonal' if shared else 'state')
    assert max(abs(p.e_tot-r.rayleigh) for p, r in zip(roots, refs)) > 1.e-8
    energies = np.array([a.e_tot, t.e_tot, t.e_tot, t.e_tot])
    assert_allclose(np.diag(so.hamiltonian-so.soc)+so.offset, energies, atol=1.e-11, rtol=0.)
    assert_allclose(so.soc, det.state_interaction([a, t], z).soc, atol=1.e-11, rtol=0.)
    tr = spin.transition(a, b)
    assert_allclose(tr.spin_blocks(True), a.transition(b).spin_blocks(True),
                    atol=1.e-10, rtol=0.)
    assert_allclose(tr.dipole(), tr.dipole([1., -.2, .7]), atol=1.e-10, rtol=0.)
    assert_allclose(spin.transition(t, t).make_rdm1(True), t.make_rdm1(True),
                    atol=1.e-10, rtol=0.)
    if name != 'water':
        assert abs(tr.overlap) > 1.e-6
        with pytest.raises(ValueError, match='orthogonal'):
            spin.state_interaction([a, b], z)
    else:
        assert abs(tr.overlap) < 1.e-10
    with pytest.raises(ValueError, match='MRCI'):
        ci.transition(a, b)


@pytest.mark.parametrize('name, fit, model', [
    ('lih', False, 1), ('beh2', True, 0), ('water', False, 1),
])
def test_contracted(name, fit, model):
    _compare(name, fit, model, 'cpu')


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, fit, model', [
    ('lih', True, 0), ('beh2', False, 1), ('water', True, 0),
])
def test_gpu(name, fit, model):
    _compare(name, fit, model, 'gpu')


def test_different_order_and_phase():
    _, mc, _, _ = references('lih', False, False)[0]
    a, b = [fic_nevpt(mc, order=m) for m in (2, 3)]
    assert abs(a.e_tot-b.e_tot) > 1.e-6
    assert_allclose(spin.transition(a, b).overlap, 1., atol=1.e-11, rtol=0.)
    mc.ci *= -1.
    c = fic_nevpt(mc, order=3)
    assert_allclose(spin.transition(a, c).make_rdm1(True), -a.make_rdm1(True),
                    atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='common FIC-NEVPT'):
        spin.state_interaction([a, b], np.zeros((3, mc.mol.nao, mc.mol.nao)))


def test_shared_checks():
    _, mc, _, _ = references('beh2', False, True)[0]
    opts = dict(order=5, nfrozen=1, external_fock='shared-diagonal')
    a, b = [fic_nevpt(mc, root=i, **opts) for i in (0, 2)]
    z = np.zeros((3, mc.mol.nao, mc.mol.nao))
    with pytest.raises(ValueError, match='common FIC-NEVPT'):
        spin.state_interaction([a, replace(b, _shared=None)], z)
    with pytest.raises(ValueError, match='Hamiltonian'):
        spin.state_interaction([a, replace(b, e_ref=b.e_ref+.01)], z)
    with pytest.raises(ValueError, match='finite'):
        spin.transition(a, replace(b, c0=0.))
    with pytest.raises(MemoryError, match='max_memory'):
        spin.transition(a, b, max_memory=1.e-6)
    other = copy(b._shared)
    other.weights = np.ones(3)/3.
    with pytest.raises(ValueError, match='common state weights'):
        spin.state_interaction([a, replace(b, _shared=other)], z)
    other = copy(b._shared)
    other.eigenvalues = dict(other.eigenvalues, virtual=other.eigenvalues['virtual']+.03)
    with pytest.raises(ValueError, match='common virtual axes'):
        spin.state_interaction([a, replace(b, _shared=other)], z)
