"""One CASPT2-K energy differentiated along a common SA-CASSCF solution."""
from copy import copy

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from benchmarks.caspt2k_response import solve
from benchmarks.caspt2k_state_average import CASES, WEIGHTS, Control, reference


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name, fitted', [
    ('h4', False), ('h4-mix', True), ('lih', True), ('beh2-mix', False),
])
def test_individual_roots_and_gaps(name, fitted):
    c = Control(name, fitted)
    counts = ((1, 1), (2, 0) if name.endswith('mix') else (1, 1))
    for i, (pt, p) in enumerate(zip(c.pts, c.props)):
        assert pt.nelecas == counts[i] and pt.e_ref == c.mc.e_states[i]
        assert p.sa_info['nelecas'] == counts
        np.testing.assert_allclose(p.sa_info['weights'], WEIGHTS, atol=1.e-12, rtol=0.)
        assert p.sa_info['stationarity'] < 1.e-9
        assert p.casci_gap == p.sa_info['gaps'][i] and p.orbital_gap > 1.e-6
        fixed = pt.integral_derivatives('casci')
        assert fixed.sa_info is None
        assert np.linalg.norm(p.make_rdm1()-fixed.make_rdm1()) > 1.e-4
        np.testing.assert_allclose(p.make_rdm1(kind='expectation'),
                                   fixed.make_rdm1(kind='expectation'), atol=1.e-11)
        assert abs(p.trace_defect-fixed.trace_defect) < 1.e-11
        gradient = p.nuclear_gradient()
        assert np.max(abs(gradient.sum(0))) < 1.e-8
        assert np.max(abs(np.cross(c.mc.mol.atom_coords(), gradient).sum(0))) < 1.e-8
        if fitted:
            parts = p.fitting_gradient_components()
            np.testing.assert_allclose(sum(parts.values()),
                                       p.nuclear_gradient(components=True)['two_body'],
                                       atol=1.e-10, rtol=0.)
    for kind, op, step in c.directions():
        _, error, overlap = c.check(kind, op, step)
        assert overlap > .9999
        assert np.max(abs(error[-1])) < 2.e-8
        assert abs(error[-1, 1]-error[-1, 0]) < 2.e-8


def test_multiple_roots_in_one_mixed_block():
    c = Control('h4-extra')
    p = c.props[2]
    assert p.sa_info['nelecas'] == ((1, 1), (1, 1), (2, 0))
    assert np.isfinite(p.sa_info['gaps']).all()
    assert c.pts[2].ci.shape == (3, 1)
    _, error, overlap = c.check(*next(c.directions()))
    assert np.max(abs(error[-1])) < 1.e-8 and overlap > .9999


def test_full_cas_limit():
    mol = gto.M(atom='H 0 0 0; H 0 0 .84', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.state_average_(list(WEIGHTS)).kernel()
    # The shared orbital gradient vanishes identically with all orbitals
    # active. CASCI gives both analytic gradients without any SA equations.
    cas = mcscf.CASCI(mf, 2, 2)
    cas.fcisolver = fci.direct_spin0.FCISolver(mol)
    cas.fcisolver.nroots = 2
    cas.kernel()
    for i in [0, 1]:
        pt = solve(mc, root=i, active_basis='canonical')
        p = pt.integral_derivatives('sa-casscf')
        assert np.isinf(p.orbital_gap)
        np.testing.assert_allclose(p.nuclear_gradient(), cas.nuc_grad_method().kernel(state=i),
                                   atol=1.e-9, rtol=0.)


def test_reject_invalid_states():
    mc = reference('h4')
    pt = solve(mc, active_basis='canonical')
    with pytest.raises(ValueError, match='single-state'):
        pt.integral_derivatives('casscf')
    with pytest.raises(MemoryError, match='pair response'):
        pt.integral_derivatives('sa-casscf', max_memory=.001)
    with pytest.raises(ValueError, match='near-degenerate'):
        pt.integral_derivatives('sa-casscf', gap_tol=100.)
    mc.frozen = [0]
    with pytest.raises(ValueError, match='without constrained'):
        pt.integral_derivatives('sa-casscf')
    mc.frozen = None
    mc.ci[1] = mc.ci[0].copy()
    with pytest.raises(ValueError, match='orthogonal'):
        pt.integral_derivatives('sa-casscf')
    mc.ci[0] = np.roll(mc.ci[0], 1)
    with pytest.raises(ValueError, match='selected CI state changed'):
        pt.integral_derivatives('sa-casscf')


def test_reject_stale_ensemble_and_fit():
    mc = reference('h4-mix', True)
    with pytest.raises(ValueError, match='root is outside'):
        solve(mc, root=.5)
    pt = solve(mc, root=1, active_basis='canonical')
    p = pt.integral_derivatives('sa-casscf')
    mc.weights[:] = [.55, .45]
    with pytest.raises(ValueError, match='weights changed'):
        p.nuclear_gradient()
    with pytest.raises(ValueError, match='not stationary'):
        pt.integral_derivatives('sa-casscf')
    for invalid in [[.6, .6], [-.1, 1.1], [np.nan, .1]]:
        mc.weights[:] = invalid
        with pytest.raises(ValueError, match='nonnegative weight'):
            pt.integral_derivatives('sa-casscf')
    mc.weights[:] = WEIGHTS
    mc.with_df = copy(mc.with_df)
    with pytest.raises(ValueError, match='density fit changed'):
        p.nuclear_gradient()


def test_require_average_canonical_frozen_boundary():
    mc = reference('beh2')
    mc.mo_coeff[:, :2] = mc.mo_coeff[:, :2] @ np.array([[.8, -.6], [.6, .8]])
    pt = solve(mc, **CASES['beh2'].options)
    with pytest.raises(ValueError, match='state-averaged canonical core'):
        pt.integral_derivatives('sa-casscf')


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted', [('h4', False), ('beh2-mix', True)])
def test_gpu(name, fitted):
    c = Control(name, fitted, 'gpu')
    for i, p in enumerate(c.props):
        cpu = solve(c.mc, root=i, **c.options).integral_derivatives('sa-casscf')
        pairs = [(p.make_rdm1(), cpu.make_rdm1()), (p.eri_density(), cpu.eri_density()),
                 (p.nuclear_gradient(), cpu.nuclear_gradient())]
        if fitted:
            pairs.extend(zip(p.fitting_derivatives(), cpu.fitting_derivatives()))
        for left, right in pairs:
            np.testing.assert_allclose(left, right, atol=1.e-8, rtol=0.)
