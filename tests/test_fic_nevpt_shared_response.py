"""Order-resolved shared orbital derivatives with fixed and relaxed roots."""

import numpy as np
import pytest

from benchmarks.caspt2k_state_average import reference
from benchmarks.fic_nevpt_shared import reference as archive
from benchmarks.fic_nevpt_shared_response import MODES, Control
from electrolites._fic_nevpt_shared import SharedAxes
from electrolites.fic_nevpt import fic_nevpt


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


SHARED = 'shared-diagonal'


@pytest.mark.parametrize('name, fitted', [('beh2-full', False), ('beh2-mix', True)])
def test_moving_average(name, fitted):
    c = Control(name, fitted)
    assert c.results[0].shared_info['max_off_diagonal'] > .005
    for mode in MODES:
        c.configure(mode)
        for r, p in zip(c.results, c.props):
            dm = p.make_rdm1(by_order=True)
            traces = dm.trace(axis1=-1, axis2=-2)
            np.testing.assert_allclose(traces[1:], 0., atol=1.e-9, rtol=0.)
            assert abs(traces[0]-c.mc.mol.nelectron) < 1.e-10
            np.testing.assert_allclose(dm.sum(0), p.make_rdm1(), atol=1.e-11, rtol=0.)
            if mode == 'fixed':
                np.testing.assert_allclose(p.make_rdm1(kind='expectation'), r.make_rdm1(),
                                           atol=1.e-11, rtol=0.)
            else:
                assert p.sa_info['axis_gap'] == r.shared_info['axis_gap']
                assert (p.orbital_gap is None) == (mode == 'sa-casci')
                if mode == 'sa-casci':
                    with pytest.raises(ValueError, match='orbital response'):
                        p.nuclear_gradient()
                else:
                    g = p.nuclear_gradient(by_order=True)
                    assert np.max(abs(g.sum(1))) < 1.e-8
                    assert np.max(abs(np.cross(c.mc.mol.atom_coords(), g).sum(1))) < 1.e-8
        for kind, op, step in c.directions():
            a, errors, ov = c.check(kind, op, step, by_order=True)
            assert ov > .9999
            assert np.max(abs(errors[-1])) < 2.e-8
            assert np.max(np.ptp(errors[-1], axis=0)) < 2.e-8
            assert np.max(abs(errors[-1].sum(axis=1))) < 2.e-8
            if mode == 'fixed':
                # Keep the common axes fixed while perturbing F_t. This
                # omission must be numerically visible on both ensembles.
                up, down = [c.energy(c.mc, c.g, x*op, hold_axes=True) for x in (step, -step)]
                assert np.max(abs(a[:, 2:]-((up-down)/(2.*step))[:, 2:])) > 1.e-6


def test_shared_casci_scalar_blocks():
    mc, _ = archive('ch2-fc')
    x = fic_nevpt(mc, root=1, order=3, nfrozen=1, external_fock=SHARED)
    y = fic_nevpt(mc, root=1, order=3, nfrozen=1)
    a = x.properties().relaxed('sa-casci', mc=mc)
    b = y.properties().relaxed()
    assert np.isinf(a.sa_info['axis_gap'])
    for key in ('make_rdm1', 'eri_density'):
        np.testing.assert_allclose(getattr(a, key)(by_order=True),
                                   getattr(b, key)(by_order=True), atol=1.e-9, rtol=0.)
    with pytest.raises(ValueError, match='CASSCF'):
        x.properties().relaxed('sa-casscf', mc=mc).make_rdm1()


def test_guards():
    mc = reference('beh2')
    p = fic_nevpt(mc, order=3, external_fock=SHARED).properties()
    for mode in ('casci', 'rhf', 'casscf'):
        with pytest.raises(ValueError, match='shared-diagonal'):
            p.relaxed(mode)
    with pytest.raises(ValueError, match='matching mc'):
        p.relaxed('sa-casci')
    with pytest.raises(MemoryError, match='state-average'):
        p.relaxed('sa-casci', mc=mc, max_memory=.0001).make_rdm1()
    q = p.relaxed('sa-casci', mc=mc)
    q.make_rdm1()
    mc.weights[:] = [.5, .5]
    with pytest.raises(ValueError, match='weights changed'):
        q.make_rdm1()
    with pytest.raises(ValueError, match='weights changed'):
        p.relaxed('sa-casscf', mc=mc).make_rdm1()


def test_axis_chain_rule():
    mc, _ = archive('h4')
    axes = SharedAxes(mc)
    axes.project('core', np.empty(0), np.empty((0, 0)))
    e = np.array([-.2, .22, .61])
    t = np.array([[.3, .11, -.22], [.11, .3, .04], [-.22, .04, .25]])
    axes.project('virtual', e, t)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(4, 3, 3))
    x += x.transpose(0, 2, 1)
    h = rng.normal(size=(3, 3))
    h += h.T

    def projected(field):
        u = np.linalg.eigh(np.diag(e)+field*h)[1]
        p = np.diag(u.T @ (t+field*h) @ u)
        return (u*p) @ u.T

    step = 1.e-6
    slope = (projected(step)-projected(-step))/(2.*step)
    np.testing.assert_allclose(np.einsum('kij,ij->k', axes.fixed('virtual', x), h),
                               np.einsum('kij,ij->k', x, slope), atol=2.e-9, rtol=0.)
    with pytest.raises(ValueError, match='near-degenerate shared virtual'):
        axes.response(np.diag(e), x, 0, 0, 0, .4)
    with pytest.raises(ValueError, match='axes changed'):
        axes.response(np.diag(e)+1.e-6*h, x, 0, 0, 0, 1.e-7)


def test_degenerate_virtual_axes():
    mc = reference('lih')
    with pytest.raises(ValueError, match='near-degenerate shared virtual'):
        fic_nevpt(mc, external_fock=SHARED)
    # The full target operator is invariant to rotations of the pi orbitals.
    assert np.isfinite(fic_nevpt(mc).properties().relaxed('sa-casscf', mc=mc).dipole()).all()


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted', [('beh2-full', False), ('beh2-mix', True)])
def test_gpu(name, fitted):
    c = Control(name, fitted, 'gpu')
    gpu = c.results[1]
    cpu = fic_nevpt(c.mc, root=1, order=gpu.order, nfrozen=gpu.nfrozen,
                    renormalize=gpu.renormalize, external_fock=SHARED,
                    density_fit=c.mc.with_df if fitted else None)
    for mode in MODES:
        p, q = gpu.properties(), cpu.properties()
        if mode != 'fixed':
            p, q = [prop.relaxed(mode, mc=c.mc) for prop in (p, q)]
        keys = ['make_rdm1']
        if mode != 'fixed':
            keys.append('eri_density')
        if mode == 'sa-casscf':
            keys.append('nuclear_gradient')
        for key in keys:
            np.testing.assert_allclose(getattr(p, key)(by_order=True),
                                       getattr(q, key)(by_order=True), atol=1.e-8, rtol=0.)
        if fitted and mode != 'fixed':
            for a, b in zip(p.fitting_derivatives(by_order=True), q.fitting_derivatives(by_order=True)):
                np.testing.assert_allclose(a, b, atol=1.e-8, rtol=0.)
