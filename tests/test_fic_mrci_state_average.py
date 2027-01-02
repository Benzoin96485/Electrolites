"""State-specific FIC functional derivatives along a fixed SA-CASSCF."""
from copy import copy

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from benchmarks.caspt2k_state_average import reference
from benchmarks.fic_mrci_state_average import Control
from electrolites.fic_mrci import fic_ddci3, fic_mrci


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name, fitted, models', [
    ('h4', False, ('mrci', 'ddci3', 'mrci+q')),
    ('h4-extra', False, ('acpf', 'ddci3')),
    ('beh2-mix', True, ('aqcc', 'cepa0', 'mrci+q')),
])
def test_target_and_gap_slopes(name, fitted, models):
    c = Control(name, fitted, models=models)
    assert c.mc.nelecas == (1, 1)
    for j, (r, p) in enumerate(zip(c.results, c.props)):
        i, k = divmod(j, len(models))
        assert r.root == i and p.reference == 'sa-casscf'
        counts = (2, 0) if c.system.spins[i] else (1, 1)
        assert p.sa_info['nelecas'][i] == counts
        assert p.sa_info['gaps'][i] == p.casci_gap and p.orbital_gap > 1.e-6
        assert p.sa_info['stationarity'] < 1.e-9
        assert abs(r.e_ref-c.mc.e_states[i]) < 1.e-10
        assert abs(p.make_rdm1().trace()-c.mc.mol.nelectron) < 1.e-10
        assert p.davidson == (models[k] == 'mrci+q')
        if p.davidson:
            assert p.davidson_gap > 1.e-7
        h = p.one_body(c.mc.get_hcore(), ao_repr=True)
        g = p.two_body(c.g, ao_repr=True)
        total = r.e_tot+(r.e_davidson if p.davidson else 0.)
        assert abs(h+g+c.mc.energy_nuc()-total) < 1.e-9
        parts = p.nuclear_gradient(components=True)
        grad = parts.pop('total')
        np.testing.assert_allclose(sum(parts.values()), grad, atol=1.e-11, rtol=0.)
        assert np.max(abs(grad.sum(0))) < 1.e-8
        assert np.max(abs(np.cross(c.mc.mol.atom_coords(), grad).sum(0))) < 1.e-8
        if fitted:
            fit = p.fitting_gradient_components()
            np.testing.assert_allclose(sum(fit.values()), parts['two_body'], atol=1.e-10, rtol=0.)
    for kind, op, step in c.directions():
        # Increase very small integral fields to suppress cancellation
        # when differencing full, all-electron BeH2 energies.
        if name == 'beh2-mix' and kind != 'geometry':
            step *= 3.
        _, errors, ov = c.check(kind, op, step)
        assert ov > .9999
        last = errors[-1].reshape(-1, len(models))
        assert np.max(abs(last)) < 2.e-8
        assert np.max(np.ptp(last, axis=0)) < 2.e-8


def test_mixed_solver_guards():
    mc = reference('h4-mix', True)
    r = fic_ddci3(mc, root=1, density_fit=mc.with_df, conv_tol=1.e-10)
    assert r.root == 1
    assert r.properties('casci').sa_info is None
    with pytest.raises(ValueError, match='matching mc'):
        r.properties('sa-casscf')
    # A single-state solve would infer the (1, 1) block from mc.
    with pytest.raises(ValueError, match='matching complete CAS'):
        r.properties('casscf', mc=mc)
    with pytest.raises(ValueError, match='belongs to MRCI'):
        r.properties('sa-casscf', mc=mc, davidson=True)
    with pytest.raises(MemoryError, match='state-average'):
        r.properties('sa-casscf', mc=mc, max_memory=.00001)
    p = r.properties('sa-casscf', mc=mc)
    p.sa_info['weights'][0] = 0.
    assert p.sa_info['weights'][0] == .62
    mc.weights[:] = [.5, .5]
    with pytest.raises(ValueError, match='weights changed'):
        p.nuclear_gradient()
    with pytest.raises(ValueError, match='not stationary'):
        r.properties('sa-casscf', mc=mc)
    mc.weights[:] = [.62, .38]
    mc.ci[1] = mc.ci[0].copy()
    with pytest.raises(ValueError, match='selected spin sector'):
        fic_mrci(mc, root=1, density_fit=mc.with_df)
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
        r = fic_mrci(mc, root=i)
        assert r.e_davidson == 0.
        p = r.properties('sa-casscf', mc=mc, davidson=True)
        assert np.isinf(p.orbital_gap)
        np.testing.assert_allclose(p.nuclear_gradient(), cas.nuc_grad_method().kernel(state=i),
                                   atol=1.e-9, rtol=0.)


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted, models', [
    ('h4-extra', False, ('mrci', 'ddci3', 'mrci+q')),
    ('beh2-mix', True, ('cepa0', 'acpf', 'aqcc')),
])
def test_gpu(name, fitted, models):
    c = Control(name, fitted, 'gpu', models)
    for r, p in zip(c.results, c.props):
        cpu = fic_mrci(c.mc, r.method, root=r.root, nfrozen=r.nfrozen, conv_tol=1.e-10,
                       max_cycle=200, density_fit=c.mc.with_df if fitted else None)
        q = cpu.properties('sa-casscf', mc=c.mc, davidson=p.davidson)
        pairs = [(r.e_tot, cpu.e_tot), (p.make_rdm1(), q.make_rdm1()),
                 (p.eri_density(), q.eri_density()), (p.nuclear_gradient(), q.nuclear_gradient())]
        if fitted:
            pairs.extend(zip(p.fitting_derivatives(), q.fitting_derivatives()))
        for left, right in pairs:
            np.testing.assert_allclose(left, right, atol=1.e-8, rtol=0.)
