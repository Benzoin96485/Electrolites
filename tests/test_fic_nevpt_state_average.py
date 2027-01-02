"""Order-resolved higher FIC-NEVPT on same-spin and mixed SA-CASSCF."""
from copy import copy

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from benchmarks.caspt2k_state_average import reference
from benchmarks.fic_nevpt_state_average import Control
from electrolites.fic_nevpt import fic_nevpt


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name, fitted', [
    ('h4-extra', False), ('h4-mix', True), ('beh2', False), ('beh2-mix', True),
])
def test_order_resolved_stationarity(name, fitted):
    c = Control(name, fitted)
    mean = np.zeros((c.mc.mol.nao,)*2)
    assert c.mc.nelecas == (1, 1)
    for i, (r, p) in enumerate(zip(c.results, c.props)):
        assert r.root == i
        expected = (2, 0) if c.system.spins[i] else (1, 1)
        assert p.sa_info['nelecas'][i] == expected
        np.testing.assert_allclose(p.sa_info['weights'], c.system.weights, atol=1.e-12, rtol=0.)
        assert p.sa_info['stationarity'] < 1.e-9
        assert p.casci_gap == p.sa_info['gaps'][i] and p.orbital_gap > 1.e-6
        fixed = r.properties().relaxed()
        assert fixed.sa_info is None
        dm = p.make_rdm1(True, by_order=True)
        np.testing.assert_allclose(dm.sum(0), p.make_rdm1(True), atol=1.e-11, rtol=0.)
        assert np.linalg.norm(dm[0]-fixed.make_rdm1(True, by_order=True)[0]) > 1.e-4
        assert np.max(abs(dm[1])) < 1.e-12
        mean += c.system.weights[i]*dm[0]
        grad = p.nuclear_gradient(by_order=True)
        assert np.max(abs(grad[1])) < 1.e-11
        np.testing.assert_allclose(grad.sum(0), p.nuclear_gradient(), atol=1.e-10, rtol=0.)
        assert np.max(abs(grad.sum(1))) < 1.e-8
        assert np.max(abs(np.cross(c.mc.mol.atom_coords(), grad).sum(1))) < 1.e-8
        if fitted:
            fit = p.fitting_gradient_components(by_order=True)
            parts = p.nuclear_gradient(by_order=True, components=True)
            np.testing.assert_allclose(sum(fit.values()), parts['two_body'], atol=1.e-10, rtol=0.)
    # Each target CAS energy has an orbital response, while its weighted
    # average is stationary and recovers the ordinary SA-CASSCF density.
    np.testing.assert_allclose(mean, c.mc.make_rdm1(), atol=1.e-8, rtol=0.)
    for field in c.directions():
        _, errors, ov = c.check(*field, by_order=True)
        assert ov > .9999
        assert np.max(abs(errors[-1])) < 2.e-8
        assert np.max(np.ptp(errors[-1], axis=0)) < 2.e-8
        assert np.max(abs(errors[-1].sum(axis=1))) < 2.e-8


def test_reference_guards():
    mc = reference('h4-extra')
    for invalid in [-1, 3, True, .5]:
        with pytest.raises(ValueError, match='root'):
            fic_nevpt(mc, root=invalid)
    r = fic_nevpt(mc, root=1)
    with pytest.raises(ValueError, match='single-state'):
        r.properties().relaxed('casscf', mc=mc).make_rdm1()
    with pytest.raises(ValueError, match='matching mc'):
        r.properties().relaxed('sa-casscf')
    with pytest.raises(MemoryError, match='state-average'):
        r.properties().relaxed('sa-casscf', mc=mc, max_memory=.00001).make_rdm1()
    p = r.properties().relaxed('sa-casscf', mc=mc)
    p.sa_info['weights'][0] = 0.
    assert p.sa_info['weights'][0] == .5
    mc.weights[:] = [.3, .5, .2]
    with pytest.raises(ValueError, match='weights changed'):
        p.nuclear_gradient()
    with pytest.raises(ValueError, match='not stationary'):
        r.properties().relaxed('sa-casscf', mc=mc).make_rdm1()
    mc.ci[0], mc.ci[1] = mc.ci[1], mc.ci[0]
    with pytest.raises(ValueError, match='selected CI state changed'):
        r.properties().relaxed('sa-casscf', mc=mc).make_rdm1()


def test_ri_guards():
    mc = reference('h4-mix', True)
    with pytest.raises(ValueError, match='explicit fit'):
        fic_nevpt(mc, root=1)
    r = fic_nevpt(mc, root=1, density_fit=mc.with_df)
    p = r.properties().relaxed('sa-casscf', mc=mc)
    assert p.df_info is not None
    mc.with_df = copy(mc.with_df)
    with pytest.raises(ValueError, match='density fit changed'):
        p.nuclear_gradient()


def test_full_active_limit():
    mol = gto.M(atom='H 0 0 0; H 0 0 .84', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.state_average_([.62, .38]).kernel()
    cas = mcscf.CASCI(mf, 2, 2)
    cas.fcisolver = fci.direct_spin0.FCISolver(mol)
    cas.fcisolver.nroots = 2
    cas.kernel()
    for i in [0, 1]:
        p = fic_nevpt(mc, root=i).properties().relaxed('sa-casscf', mc=mc)
        assert np.isinf(p.orbital_gap)
        grad = p.nuclear_gradient(by_order=True)
        assert np.max(abs(grad[1:])) < 1.e-12
        np.testing.assert_allclose(grad[0], cas.nuc_grad_method().kernel(state=i),
                                   atol=1.e-9, rtol=0.)


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted', [('h4-extra', False), ('beh2-mix', True)])
def test_gpu(name, fitted):
    c = Control(name, fitted, 'gpu')
    for i, (r, p) in enumerate(zip(c.results, c.props)):
        cpu = fic_nevpt(c.mc, order=r.order, renormalize=r.renormalize, root=i,
                        nfrozen=r.nfrozen, density_fit=c.mc.with_df if fitted else None)
        q = cpu.properties().relaxed('sa-casscf', mc=c.mc)
        pairs = [(r.energies, cpu.energies)]
        for key in ['make_rdm1', 'eri_density', 'nuclear_gradient']:
            pairs.append((getattr(p, key)(by_order=True), getattr(q, key)(by_order=True)))
        if fitted:
            pairs.extend(zip(p.fitting_derivatives(by_order=True),
                             q.fitting_derivatives(by_order=True)))
        for left, right in pairs:
            np.testing.assert_allclose(left, right, atol=1.e-8, rtol=0.)
