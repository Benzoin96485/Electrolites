"""FIC-NEVPT target diagonals in a shared ensemble frame."""
from copy import copy

import numpy as np
import pytest
from pyscf import mcscf

from benchmarks.caspt2k_state_average import Fields
from benchmarks.fic_nevpt_shared import axes, dense, reference
from electrolites._fic_nevpt_shared import AXIS_GAP, SharedAxes
from electrolites.fic_nevpt import fic_nevpt


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


SHARED = 'shared-diagonal'


@pytest.mark.parametrize('name, lower', [
    ('archive', 5.e-8), ('beh2', 3.e-5), ('ch2-small-fc', 2.e-6), ('ch2-fc', 0.),
])
def test_native_orders(name, lower):
    mc, ref = reference(name)
    for i in range(2):
        opts = dict(root=i, order=6, nfrozen=ref['nfrozen'])
        state = fic_nevpt(mc, **opts)
        shared = fic_nevpt(mc, **opts, external_fock=SHARED)
        assert state.shared_info is None and state.external_fock == 'state'
        assert shared.external_fock == SHARED
        info = shared.shared_info
        np.testing.assert_array_equal(info['weights'], [.5, .5])
        info['weights'][0] = 0.
        assert shared.shared_info['weights'][0] == .5
        native = np.array(ref['energies'][i][2:])
        np.testing.assert_allclose(shared.energies[2:], native, atol=6.e-10, rtol=0.)
        assert abs(np.sqrt(shared.c0)-ref['c0'][i]) < 6.e-9
        if lower:
            assert info['max_off_diagonal'] > 1.e-4 and info['axis_gap'] > AXIS_GAP
            assert np.max(abs(state.energies[2:]-native)) > lower
        else:
            assert info['max_off_diagonal'] == 0. and np.isinf(info['axis_gap'])
            np.testing.assert_allclose(state.energies, shared.energies, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('name, fitted', [('beh2', False), ('beh2-mix', True)])
def test_determinant_control(name, fitted):
    c = Fields(name, fitted)
    mc = c.mc
    fbar = axes(mc, c.g)
    opts = dict(order=4, renormalize=True, nfrozen=1, external_fock=SHARED,
                density_fit=mc.with_df if fitted else None)
    for i, state in enumerate(c.states(mc)):
        r = fic_nevpt(mc, root=i, **opts)
        truth = dense(state, c.g, r, fbar)
        np.testing.assert_allclose(r.energies[2:], truth[2:], atol=1.e-11, rtol=0.)
        mean = dense(state, c.g, r, fbar, 'average')
        assert np.max(abs(mean[2:]-truth[2:])) > 1.e-8
        assert abs(np.trace(r.make_rdm1())-mc.mol.nelectron) < 1.e-10


def test_arbitrary_input_axes():
    mc, _ = reference('beh2')
    r = fic_nevpt(mc, external_fock=SHARED)
    u = np.eye(mc.mo_coeff.shape[1])
    rng = np.random.default_rng(73)
    for part in (slice(0, mc.ncore), slice(mc.ncore+mc.ncas, None)):
        u[part, part] = np.linalg.qr(rng.normal(size=u[part, part].shape))[0]
    mc.mo_coeff = mc.mo_coeff @ u
    q = fic_nevpt(mc, external_fock=SHARED)
    np.testing.assert_allclose(q.energies, r.energies, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(q.make_rdm1(True), r.make_rdm1(True), atol=1.e-10, rtol=0.)


def test_explicit_ensemble():
    mc, _ = reference('h4')
    with pytest.raises(ValueError, match='external_fock'):
        fic_nevpt(mc, external_fock='average')
    with pytest.raises(ValueError, match='state-averaged'):
        single = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
        single.ci = mc.ci[0]
        fic_nevpt(single, external_fock=SHARED)
    with pytest.raises(ValueError, match='shared-diagonal'):
        fic_nevpt(mc, external_fock=SHARED).properties().relaxed()
    bad = copy(mc)
    bad.ci = [mc.ci[0], mc.ci[0]]
    with pytest.raises(ValueError, match='orthogonal'):
        fic_nevpt(bad, external_fock=SHARED)
    bad.ci = [mc.ci[0], mc.ci[1]*.95]
    with pytest.raises(ValueError, match='normalized'):
        fic_nevpt(bad, external_fock=SHARED)
    mc.weights[:] = [.6, .5]
    with pytest.raises(ValueError, match='weight'):
        fic_nevpt(mc, external_fock=SHARED)


@pytest.mark.parametrize('label', ['core', 'virtual'])
def test_undefined_axes(label):
    mc, _ = reference('h4')
    axes = SharedAxes(mc)
    f = np.array([[1., .1], [.1, .2]])
    for gap in (0., AXIS_GAP*.5, AXIS_GAP):
        with pytest.raises(ValueError, match='near-degenerate shared '+label):
            axes.project(label, np.array([0., gap]), f)
    np.testing.assert_array_equal(axes.project(label, np.array([0., AXIS_GAP*2]), f), [1., .2])


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted', [('beh2', False), ('beh2-mix', True)])
def test_gpu(name, fitted):
    c = Fields(name, fitted)
    opts = dict(order=6, root=1, renormalize=fitted, nfrozen=int(fitted),
                density_fit=c.mc.with_df if fitted else None, external_fock=SHARED)
    a = fic_nevpt(c.mc, **opts)
    b = fic_nevpt(c.mc, backend='gpu', **opts)
    np.testing.assert_allclose(a.energies, b.energies, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(a.make_rdm1(True), b.make_rdm1(True), atol=1.e-10, rtol=0.)
