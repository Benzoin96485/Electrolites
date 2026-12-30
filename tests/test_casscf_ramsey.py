"""Variational orbital response vs an independently projected determinant Hamiltonian."""
from functools import lru_cache

import numpy as np
import pytest
from pyscf import gto, mcscf, scf

from benchmarks.casscf_ramsey import CASES, H3, WATER, Projected, reference
from electrolites import cas_ramsey, casscf_ramsey as ramsey, nmr

PAIRS = [(0, 1), (1, 0)]


def gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    return cp


@lru_cache(None)
def case(name):
    return reference(name)


@pytest.mark.parametrize('name', ['h3', 'h4', 'lih', 'lih2', 'water'])
def test_hessians_and_field_gradients(name):
    mc = case(name)
    q = ramsey.spin_spin(mc, PAIRS, details=True)
    assert q['gradient_norm'] < 1.e-7 and q['residual'] < 1.e-9
    ref = cas_ramsey.spin_spin(mc, pairs=PAIRS)
    for t, k in q['K'].items():
        np.testing.assert_allclose(q['K_fixed'][t], ref['K'][t], rtol=0., atol=1.e-8)
        np.testing.assert_allclose(q['K_fixed'][t]+q['K_relax'][t], k, atol=1.e-11)
        np.testing.assert_allclose(k[0], k[1].T, atol=1.e-10)
    assert np.max(abs(q['K_relax']['dso'])) == 0.
    assert np.max(abs(q['K_relax']['fc'])) > .01
    assert np.max(abs(q['K_relax']['pso'])) > 1.e-6
    assert np.max(abs(q['K_iso']['fc_sd'])) < 1.e-9
    # The full-space determinant projection has no dependence on the
    # production density, operator derivative or CI resolvent code.
    p = Projected(mc)
    e, grad, _ = p.evaluate(('real',), np.zeros(p.nr), p.h)
    assert abs(e) < 1.e-9
    assert abs(np.linalg.norm(grad)-q['gradient_norm']) < 2.e-10
    assert set(q['channels']) == {'real', 'spin', 'pso', 'imag_spin'}
    for key, channel in q['channels'].items():
        assert channel['min_curvature'] > 0.
        a, b = p.hessian(key, 4.e-5)
        c, d = p.hessian(key, 2.e-5)
        h = channel['hessian']
        np.testing.assert_allclose(h, h.T, atol=1.e-12)
        np.testing.assert_allclose((4*c-a)/3, h, rtol=0., atol=2.e-8)
        np.testing.assert_allclose((4*d-b)/3, channel['rhs'], rtol=0., atol=1.e-7)
        if b.size:
            z = channel['response']
            np.testing.assert_allclose(h @ z, -channel['rhs'], atol=1.e-10)
            assert np.linalg.eigvalsh(channel['rhs'].T @ z).max() < 1.e-9


@pytest.mark.parametrize('name', ['h3', 'lih'])
def test_relaxed_fields(name):
    mc = case(name)
    q = ramsey.spin_spin(mc, [(0, 1)])
    p = Projected(mc)
    for label, target, h in [('spin', q['K_spin'][0], .0005), ('pso', q['K']['pso'][0], .002)]:
        # Sample contact, both mixed orders, SD-SD and off-diagonal PSO.
        indices = ([(0, 0), (0, 4), (6, 0), (2, 5), (3, 3)] if label == 'spin'
                   else [(0, 0), (1, 2), (2, 1)])
        a, ov1, g1 = p.finite_fields(label, h, indices)
        b, ov2, g2 = p.finite_fields(label, h/2, indices)
        assert min(ov1, ov2) > .999 and max(g1, g2) < 2.e-11
        extrap = (4*b-a)/3
        for i, j in indices:
            assert abs(extrap[i, j]-target[i, j]) < 1.e-6
        if label == 'spin':
            assert abs(b[0, 0]-target[0, 0]) < .27*abs(a[0, 0]-target[0, 0])


def test_full_active_limit():
    mf = case('h3')._scf
    mc = mcscf.CASCI(mf, mf.mol.nao, 2).run()
    q = ramsey.spin_spin(mc, PAIRS)
    ref = cas_ramsey.spin_spin(mf, pairs=PAIRS)
    assert len(q['orbital_pairs']) == 0
    for t, k in q['K'].items():
        assert np.max(abs(q['K_relax'][t])) == 0.
        np.testing.assert_allclose(k, ref['K'][t], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(q['K_spin'], ref['K_spin_ms'][0, 1], atol=1.e-9)


def test_rhf_limit():
    mol = gto.M(atom=WATER, basis='sto-3g', unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    q = ramsey.spin_spin(mf)
    ref = nmr.spin_spin(mf)
    assert q['ci_size'] == 1 and q['min_metric'] == pytest.approx(2.)
    assert q['pairs'] == ref['pairs']
    for t, k in ref['K'].items():
        np.testing.assert_allclose(q['K'][t], k, rtol=0., atol=2.e-8)
        if t not in ('dso', 'total'):
            assert np.max(abs(q['K_fixed'][t])) < 1.e-12


def test_orbital_gauge_selection_and_isotopes():
    mc = case('lih')
    q = ramsey.spin_spin(mc, PAIRS)
    rng = np.random.default_rng(814)
    new = mc.copy()
    c = new.mo_coeff = mc.mo_coeff.copy()
    for idx in (slice(1, 3), slice(3, None)):
        size = c[:, idx].shape[1]
        c[:, idx] = c[:, idx] @ np.linalg.qr(rng.normal(size=(size, size)))[0]
    for terms in (('pso', 'dso'), ('sd',), ('fc',), ('fc', 'sd')):
        b = ramsey.spin_spin(new, PAIRS, terms=terms, g_factors={1: -q['g_factors'][1]})
        expected = set(terms) | {'total'}
        if 'fc' in terms and 'sd' in terms:
            expected.add('fc_sd')
        assert set(b['K']) == expected
        for t in expected-{'total'}:
            np.testing.assert_allclose(b['K'][t], q['K'][t], atol=1.e-9)
            np.testing.assert_allclose(b['J'][t], -q['J'][t], atol=1.e-8)


def test_spatial_tensor_covariance(monkeypatch):
    mc = case('h3')
    rotation = np.linalg.qr(np.random.default_rng(2026).normal(size=(3, 3)))[0]
    xyz = mc.mol.atom_coords() @ rotation+[3., -2., 5.]
    monkeypatch.setitem(CASES, 'rot', ([('H', x) for x in xyz], '6-31g', 1, 2, 2))
    a = ramsey.spin_spin(mc)
    b = ramsey.spin_spin(reference('rot'))
    for part in ('K', 'K_fixed', 'K_relax'):
        for term, k in a[part].items():
            np.testing.assert_allclose(rotation.T @ k @ rotation, b[part][term],
                                       rtol=0., atol=2.e-7)


def test_instabilities_and_nonstationarity():
    mol = gto.M(atom='H 0 0 0; H 3.6 0 0', basis='sto-3g', unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run()
    with pytest.raises(ValueError, match='unstable or singular spin'):
        ramsey.spin_spin(mf)
    with pytest.raises(ValueError, match='unstable or singular spin'):
        ramsey.spin_spin(case('lih2')._scf)
    # The converged multiconfiguration reference removes this instability.
    assert ramsey.spin_spin(case('lih2'))['channels']['spin']['min_curvature'] > .5
    mol = gto.M(atom=H3, basis='6-31g', charge=1, unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run()
    with pytest.raises(ValueError, match='nonstationary'):
        ramsey.spin_spin(mcscf.CASCI(mf, 2, 2).run())
    # A fully occupied active orbital and doubly occupied inactive pair
    # generate a redundant rotation with zero tangent norm.
    with pytest.raises(ValueError, match='tangent metric'):
        ramsey.spin_spin(mcscf.CASCI(case('lih')._scf, 1, 2).run())


def test_reference_guards():
    mc = case('h3')
    for kw in (dict(grad_tol=-1), dict(tol=np.nan), dict(gap_tol=True),
               dict(stability_tol=np.inf), dict(metric_tol=0), dict(pairs=[(1, 1)]),
               dict(terms=()), dict(details=1), dict(terms='foo'), dict(nquad=0),
               dict(g_factors={-1: 1.})):
        with pytest.raises(ValueError):
            ramsey.spin_spin(mc, **kw)
    with pytest.raises(MemoryError):
        ramsey.spin_spin(mc, max_memory=1.e-5)
    m = mc.copy()
    m.mo_coeff = mc.mo_coeff[:, :-1]
    with pytest.raises(ValueError, match='complete'):
        ramsey.spin_spin(m)
    m.mo_coeff = mc.mo_coeff.astype(complex)
    with pytest.raises(ValueError, match='real'):
        ramsey.spin_spin(m)
    m.mo_coeff = mc.mo_coeff
    m.e_tot += .01
    with pytest.raises(ValueError, match='reference energy'):
        ramsey.spin_spin(m)
    m.frozen = [0]
    with pytest.raises(NotImplementedError, match='frozen'):
        ramsey.spin_spin(m)
    m.frozen = None
    m.weights = [.5, .5]
    with pytest.raises(NotImplementedError, match='single-state'):
        ramsey.spin_spin(m)
    m = scf.UHF(gto.M(atom=H3, basis='sto-3g', spin=1, unit='Bohr', verbose=0))
    with pytest.raises(NotImplementedError, match='singlet'):
        ramsey.spin_spin(m)


@pytest.mark.parametrize('name', ['h3', 'lih', 'water'])
@pytest.mark.parametrize('device,solver', [('cpu', 'iterative'), ('gpu', 'dense'),
                                           ('gpu', 'iterative')])
def test_ci_and_orbital_backends(name, device, solver):
    if device == 'gpu':
        cp = gpu()
        from electrolites import fci_gpu
        before = fci_gpu.STATS.copy()
    mc = case(name)
    ref = ramsey.spin_spin(mc, PAIRS, details=True)
    if device == 'gpu':
        mc = mc.copy()
        mc.mo_coeff = cp.asarray(mc.mo_coeff)
    q = ramsey.spin_spin(mc, PAIRS, backend=device, solver=solver, details=True)
    assert q['residual'] < 1.e-9
    assert q['backend'] == device and q['solver'] == solver
    for t, x in ref['K'].items():
        np.testing.assert_allclose(q['K'][t], x, rtol=0., atol=3.e-7)
    for t, x in ref['channels'].items():
        for k in ('rhs', 'hessian', 'response'):
            if k in x:
                np.testing.assert_allclose(q['channels'][t][k], x[k], rtol=1.e-7, atol=5.e-8)
    if device == 'gpu':
        assert fci_gpu.STATS['rdm'] > before['rdm']
        assert fci_gpu.STATS['sigma_cpu'] == before['sigma_cpu']
        if solver == 'iterative':
            assert fci_gpu.STATS['sigma'] > before['sigma']


def test_native_gpu_casscf():
    gpu()
    from electrolites import casscf_gpu
    mc0 = case('h3')
    mf = scf.RHF(mc0.mol).to_gpu().run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    hf = ramsey.spin_spin(mf, PAIRS, backend='gpu')
    hf0 = nmr.spin_spin(mc0._scf, PAIRS)
    np.testing.assert_allclose(hf['K']['total'], hf0['K']['total'], atol=1.e-7)
    mc = casscf_gpu.CASSCF(mf, 2, 2, density_fit=False)
    mc.fcisolver.conv_tol = 1.e-17
    mc.fcisolver.conv_tol_residual = 1.e-11
    mc.fcisolver.lindep = 1.e-22
    mc.run(conv_tol=1.e-13, conv_tol_grad=3.e-9, max_cycle_macro=100,
           ah_lindep=1.e-24, ah_conv_tol=1.e-15)
    q = ramsey.spin_spin(mc, PAIRS, backend='gpu')
    ref = ramsey.spin_spin(mc0, PAIRS)
    assert abs(q['e_tot']-ref['e_tot']) < 1.e-9
    for t, x in ref['K'].items():
        np.testing.assert_allclose(q['K'][t], x, rtol=0., atol=3.e-7)


def test_direct_ci_budget():
    mc = case('n2')
    ref = ramsey.spin_spin(mc, solver='dense')
    rotated = mc.copy()
    rotated.mo_coeff = mc.mo_coeff.copy()
    c = rotated.mo_coeff[:, :mc.ncore]
    c[:] = c @ np.linalg.qr(np.random.default_rng(81).normal(size=(mc.ncore, mc.ncore)))[0]
    q = ramsey.spin_spin(rotated, max_memory=70.)
    assert q['ci_size'] == 1225 and q['solver'] == 'iterative'
    assert q['memory_mb'] < 70. < ref['memory_mb']
    assert q['residual'] < 1.e-9
    for t, x in ref['K'].items():
        np.testing.assert_allclose(q['K'][t], x, rtol=0., atol=3.e-7)
    with pytest.raises(MemoryError, match='orbital response'):
        ramsey.spin_spin(mc, max_memory=20.)


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_auto_reserves_orbitals_before_ci(device):
    if device == 'gpu':
        gpu()
    mc = case('water')
    opts = dict(pairs=[(0, 1)], max_memory=6., backend=device)
    ref = ramsey.spin_spin(mc, [(0, 1)])
    assert ref['solver'] == 'dense' and ref['memory_mb'] > 6.
    with pytest.raises(MemoryError):
        ramsey.spin_spin(mc, solver='dense', **opts)
    q = ramsey.spin_spin(mc, **opts)
    assert q['solver'] == 'iterative' and q['memory_mb'] <= 6.
    for t, k in ref['K'].items():
        np.testing.assert_allclose(q['K'][t], k, rtol=0., atol=3.e-7)
