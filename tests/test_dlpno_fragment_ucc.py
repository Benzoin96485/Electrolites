"""Relaxed ROHF/QRO fragment CCSD derivatives and branch invariants."""
from itertools import combinations_with_replacement

import numpy as np
import pytest
from pyscf import cc, gto, scf

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, STRESS, TAIL, topology
from benchmarks.dlpno_fragment_open import differences, solve
from benchmarks.dlpno_fragment_ucc import _values, direction, problem
from electrolites.dlpno.reference_cpu import CPUUDLPNO


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')
    return cp


@pytest.mark.parametrize('case, kind', [('doublet', 'rohf'), ('triplet', 'qro'), ('early', 'rohf')])
def test_two_generations_and_displaced_energy(case, kind):
    mol, opts = problem(case)
    opts['qro_fock'] = 'average' if kind == 'rohf' else 'spin_blocks'
    s = solve(mol, opts, kind=kind, ccsd=True)
    signature = topology(s)
    terms = {k: v.copy() for k, v in s.fragment_plan.pair_terms.items()}
    assert signature['distant'] and signature['links']
    assert any(i > j for i, j in zip(signature['mp2_ranks'], signature['ranks'], strict=True))
    assert abs(s.e['pno_trunc']) > 1.e-5 and abs(s.e['dipole']) > 1.e-6
    if case == 'early':
        assert all(signature['strong'])
        assert s.e['weak'] == 0. and abs(s.e['sc_lmp2']) > 1.e-5
    else:
        assert not all(signature['strong'])
        assert abs(terms['weak'][1, 2]) > 1.e-6
    method = s.Gradients()
    g = method.kernel()
    info = method.diagnostics['fragments']
    assert info['strong'] == sum(signature['strong'])
    assert info['max_energy_error'] < 1.e-10
    assert tuple(info['mp2_ranks']) == signature['mp2_ranks']
    assert tuple(info['ccsd_ranks']) == signature['ranks']
    assert method.diagnostics['ccsd']['lambda_solves'] == 1
    assert method.diagnostics['lmp2']['lambda_solves'] == 1
    assert np.max(abs(g.sum(axis=0))) < 1.e-8
    local = s.nuc_grad_method(level='ccsd', integral_backend='local', ri_backend='cpu')
    order = [mol.natm-1, 0]
    np.testing.assert_allclose(local.kernel(order), g[order], atol=3.e-9, rtol=0.)
    assert topology(s) == signature
    for key, original in terms.items():
        np.testing.assert_array_equal(s.fragment_plan.pair_terms[key], original)
    dr = direction(mol)
    for _, fd in differences(s, opts, dr, (4.e-4, 2.e-4), kind=kind, ccsd=True):
        assert abs(fd['tot'] - np.sum(dr*g)) < 1.e-8


def test_fragment_replay_rejects_branch_changes():
    mol, opts = problem('doublet')
    s = solve(mol, opts, ccsd=True)
    method = s.nuc_grad_method()
    method.kernel([0])
    with pytest.raises(NotImplementedError, match='fragment'):
        s.nuc_grad_method(level='mp2')
    with pytest.raises(NotImplementedError, match='fragment'):
        method.replay(fixed_pnos=True)
    with pytest.raises(ValueError, match='adjoint'):
        s.nuc_grad_method(method='direct')
    plan = s.fragment_plan
    ranks = plan.mp2_ranks
    plan.mp2_ranks = ranks[:-1]+(-1,)
    with pytest.raises(RuntimeError, match='MP2 PNO ranks'):
        method.kernel([1])
    assert method.de is method.energy is None
    plan.mp2_ranks = ranks
    s.strong[0] = False
    with pytest.raises(RuntimeError, match='strong pair'):
        method.kernel([1])
    s.strong[0] = True
    x = s.Xpno[0]
    s.Xpno[0] = x[:, :-1]
    with pytest.raises(RuntimeError, match='CCSD PNO ranks'):
        method.kernel([1])
    s.Xpno[0] = x
    # Preserve the sum of all fragment energies. Checking that sum
    # alone would miss this error.
    plan.pair_terms['lccsd'][0, 0] += 1.e-5
    plan.pair_terms['lccsd'][1, 1] -= 1.e-5
    with pytest.raises(RuntimeError, match='fragment energies'):
        method.kernel([1])
    assert method.de is method.energy is None


def test_almost_degenerate_virtual_fock_blocks():
    mol, opts = problem('near')
    s = solve(mol, opts, ccsd=True)
    gap = min(np.min(np.diff(e)) for e in s.ea+s.eb if len(e) > 1)
    assert gap < 1.e-8
    g = s.nuc_grad_method().kernel()
    dr = direction(mol)
    for _, fd in differences(s, opts, dr, (4.e-4, 2.e-4), ccsd=True):
        assert abs(fd['tot'] - np.sum(dr*g)) < 1.e-8


def test_fragment_objectives_close_and_validate():
    mol, opts = problem('doublet')
    s = solve(mol, opts, ccsd=True)
    plan = s.fragment_plan
    method = s.nuc_grad_method()
    total = method.kernel()
    ref = method.fragment_kernel(term='reference')
    assert abs(method.energy - s.e['ref']) < 1.e-10
    np.testing.assert_allclose(ref, s.mf.nuc_grad_method().kernel(), atol=1.e-8, rtol=0.)
    corr = method.fragment_kernel()
    assert abs(method.energy - s.e['corr']) < 1.e-10
    pairs = list(combinations_with_replacement(range(plan.nfrag), 2))
    by_pair = sum(method.fragment_kernel(p) for p in pairs)
    by_term = sum(method.fragment_kernel(term=k) for k in plan.pair_terms)
    for parts in (corr, by_pair, by_term):
        np.testing.assert_allclose(parts+ref, total, atol=1.e-9, rtol=0.)
    # Mixed diagonal and off-diagonal entries are counted only once.
    a = method.fragment_kernel((0, 1), term='lccsd')
    b = method.fragment_kernel([1, 0], atmlst=[4, 0], term='lccsd')
    np.testing.assert_allclose(a[[4, 0]], b, atol=1.e-11, rtol=0.)
    assert np.max(abs(b[0])) > 1.e-12  # derivative on a *third* fragment
    assert abs(method.energy-plan.pair_terms['lccsd'][0, 1]) < 1.e-10
    assert method.diagnostics['fragments']['target']['pair'] == (0, 1)
    for pair, term in [((0, 0), 'reference'), ((1, 3), None), ((-1, 1), None),
                       ((True, 0), None), ((1,), 'dipole'), (0, None), (None, 'ccsd')]:
        with pytest.raises(ValueError):
            method.fragment_kernel(pair, term=term)
        assert method.energy is None and method.de is None
    np.testing.assert_array_equal(method.fragment_kernel((1, 1), term='dipole'),
                                  np.zeros_like(total))
    assert method.energy == 0.
    np.testing.assert_allclose(method.kernel([0]), total[:1], atol=1.e-10, rtol=0.)
    standalone = solve(mol, opts)
    with pytest.raises(NotImplementedError, match='fragment CCSD'):
        standalone.nuc_grad_method().fragment_kernel()
    unpartitioned = CPUUDLPNO(s.mf, reference='rohf', triples=None,
                             auxbasis=opts['auxbasis'], c_lmo=s.orb.C_lmo)
    with pytest.raises(NotImplementedError, match='fragment CCSD'):
        unpartitioned.nuc_grad_method().fragment_kernel()
    independent_singles = CPUUDLPNO(s.mf, reference='rohf', triples=None,
                                    fragments=opts['fragments'], cc_convention='nev_doublet')
    with pytest.raises(NotImplementedError, match='independent singles'):
        independent_singles.nuc_grad_method()


@pytest.mark.parametrize('case, driver', [('early', 'cpu'), ('doublet', 'cpu'), ('doublet', 'gpu')])
def test_fragment_component_displaced_ledger(case, driver, monkeypatch):
    if driver == 'gpu':
        _device()
    monkeypatch.setenv('DLPNO_OPEN_CCSD_SOURCE_CHECK', '1')
    mol, opts = problem(case)
    opts['qro_fock'] = 'spin_blocks'
    settings = dict(driver=driver, ccsd=True, kind='qro')
    parent = solve(mol, opts, **settings)
    d = direction(mol)
    method = parent.nuc_grad_method(ri_backend=driver,
                                    backend='cupy' if driver == 'gpu' else 'numpy')
    if case == 'early':
        targets = [((1, 2), 'sc_lmp2')]
    else:
        targets = [(None, 'reference'), ((0, 1), 'lccsd'), ((1, 2), 'weak'),
                   ((0, 1), 'pno_trunc'), ((0, 2), 'dipole')]
    fd = list(differences(parent, opts, d, (4.e-4, 2.e-4),
                          collect=lambda s: _values(s, targets), **settings))
    for pair, term in targets:
        g = method.fragment_kernel(pair, term=term)
        assert abs(method.energy) > 1.e-9
        assert np.max(abs(g.sum(axis=0))) < 1.e-8
        for _, values in fd:
            assert abs(values[pair, term]-np.sum(g*d)) < 1.e-8
    zero = method.fragment_kernel((0, 0), term='dipole')
    np.testing.assert_array_equal(zero, np.zeros_like(zero))


def test_expanded_limit_independent_df_uccsd():
    mol, opts = problem('full')
    s = solve(mol, opts, ccsd=True)
    g = s.nuc_grad_method().kernel()
    dr = direction(mol)

    def canonical(mf):
        c = cc.UCCSD(mf.to_uhf()).density_fit(auxbasis=opts['auxbasis'])
        # Tight amplitude convergence takes about 100 cycles here.
        c.max_cycle = 240
        c.conv_tol, c.conv_tol_normt = 1.e-13, 1.e-11
        c.kernel()
        assert c.converged
        return c.e_tot

    assert abs(canonical(s.mf) - s.e['tot']) < 1.e-10
    fd = []
    for h in (8.e-4, 4.e-4):
        e = []
        for sign in (1, -1):
            m = mol.copy().set_geom_(mol.atom_coords()+sign*h*dr, unit='Bohr')
            mf = scf.ROHF(m).run(conv_tol=5.e-13, conv_tol_grad=2.e-9)
            assert mf.converged
            e.append(canonical(mf))
        fd.append((e[0]-e[1])/(2*h))
    assert abs((4*fd[1]-fd[0])/3 - np.sum(dr*g)) < 5.e-9


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
def test_single_occupancy_diagonals_only(driver):
    if driver == 'gpu':
        _device()
    m = gto.M(atom='H 0 0 0; He .3 .44 2.7', spin=2, charge=1, basis='def2-svp', verbose=0)
    opts = dict(STRESS, **CONVERGENCE, fragments=[[0], [1]], pair_levels={(0, 1): TAIL},
                qro_fock='average', auxbasis='def2-svp-ri')
    parent = solve(m, opts, driver=driver, ccsd=True)
    method = parent.nuc_grad_method(ri_backend=driver, backend='cupy' if driver == 'gpu' else 'numpy')
    g = method.kernel([1])
    assert 'lmp2' not in method.diagnostics
    assert method.profile['spin_pairs'] == 0
    dr = np.zeros((2, 3))
    dr[1, 2] = 1.
    (_, fd), = differences(parent, opts, dr, [2.e-4], driver=driver, ccsd=True)
    assert abs(fd['dipole']) > 1e-7
    assert abs(fd['tot']-g[0, 2]) < 2e-8


@pytest.mark.parametrize('driver', ['gpu', 'gpu-scf'])
def test_real_device_high_spin_replay(driver):
    cp = _device()
    mol, opts = problem('triplet' if driver == 'gpu' else 'doublet')
    opts['qro_fock'] = 'spin_blocks'
    settings = dict(kind='qro', driver=driver, ccsd=True)
    obj = solve(mol, opts, **settings)
    s = getattr(obj, 'solver', obj)
    if driver == 'gpu-scf':
        assert isinstance(s.mf.mo_coeff, cp.ndarray)
    d = obj.nuc_grad_method(backend='cupy', ri_backend='gpu')
    g = d.kernel()
    assert d.diagnostics['ccsd']['operator']
    assert d.diagnostics['fragments']['max_energy_error'] < 2.e-9
    host = CPUUDLPNO(s.mf.to_cpu() if driver == 'gpu-scf' else s.mf, reference='qro',
                     triples=None, c_lmo=s.orb.C_lmo, **opts)
    host.kernel()
    assert topology(host) == topology(s)
    np.testing.assert_allclose(g, host.nuc_grad_method().kernel(), atol=1.e-8, rtol=0.)
    dr = direction(mol)
    (_, fd), = differences(obj, opts, dr, [2.e-4], **settings)
    assert abs(np.sum(dr*g)-fd['tot']) < 2.e-8


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
def test_frozen_core_single_without_a_doubles_pair(driver):
    if driver == 'gpu':
        _device()
    mol = gto.M(atom='B 0 0 0; H .18 .24 1.21', spin=1, charge=3, basis='def2-svp', verbose=0)
    opts = dict(STRESS, **CONVERGENCE, fragments=[[0], [1]], pair_levels={(0, 1): 'tight'},
                qro_fock='spin_blocks', auxbasis='def2-svp-ri')
    settings = dict(driver=driver, kind='qro', ccsd=True)
    parent = solve(mol, opts, **settings)
    s = getattr(parent, 'solver', parent)
    assert s.ncore == s.n == s.ns == 1 and not s.sop
    method = parent.nuc_grad_method(ri_backend=driver,
                                    backend='cupy' if driver == 'gpu' else 'numpy')
    g = method.fragment_kernel(term='lccsd')
    assert -6.e-10 < method.energy < -4.e-10
    assert method.diagnostics['ccsd']['lambda_solves'] == 1
    assert 'lmp2' not in method.diagnostics
    d = np.zeros_like(g)
    d[1, 2] = 1.
    for _, fd in differences(parent, opts, d, [1.e-3, 5.e-4], **settings):
        assert abs(fd['lccsd']) > 1.e-11
        assert abs(g[1, 2]-fd['lccsd']) < 5.e-12


def test_gpu_checked_boys_and_led_parent():
    _device()
    from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T

    mol, _ = problem('doublet')
    mf = scf.UHF(mol).run(conv_tol=5.e-13, conv_tol_grad=2.e-9, max_cycle=150)
    assert mf.converged
    rules = dict(CONVERGENCE, fragments=[[0, 1], [2, 3], [4]],
                 pair_levels={(0, 0): dict(T_CUT_PNO=1.e-5),
                              (0, 1): dict(T_CUT_PNO=2.e-6, T_CUT_PNO_MP2=1.e-8),
                              (1, 2): dict(T_CUT_PAIRS=1.e-3)},
                 T_CUT_ITER=0., triples=None, qro_fock='spin_blocks', auxbasis='def2-svp-ri')
    cpu = CPUUDLPNO(mf, reference='qro', ensure_minimum=True, **rules)
    cpu.kernel()
    assert cpu.localization_info['domo']['verified_minimum']
    gpu = DLPNO_CCSD_T(mf, c_lmo=cpu.orb.C_lmo, led=True, uhf_stability=None, **rules)
    gpu.kernel()
    assert gpu.solver.localizer == 'boys_checked'
    assert abs(gpu.led.e_tot-cpu.e['tot']) < 1.e-9
    ledger = gpu.led.dispersion.copy()
    host = cpu.nuc_grad_method()
    device = gpu.nuc_grad_method(backend='cupy', ri_backend='gpu')
    np.testing.assert_allclose(device.kernel([4, 0]), host.kernel([4, 0]),
                               atol=1.e-8, rtol=0.)
    for method in (host, device):
        info = method.diagnostics['boys_domo']
        assert info['negative_modes'] == 0 and info['mode_curvature'] > 0.
    np.testing.assert_allclose(device.fragment_kernel((1, 2), term='weak'),
                               host.fragment_kernel((1, 2), term='weak'),
                               atol=1.e-8, rtol=0.)
    np.testing.assert_array_equal(gpu.led.dispersion, ledger)


def test_stationary_boys_saddle_is_visible_in_gradient_diagnostics():
    mol, opts = problem('doublet')
    stable = solve(mol, opts, ccsd=True)
    # For a two-orbital block a pi/4 rotation takes the Boys minimum
    # to the opposite stationary point, preserving its span.
    orbitals = stable.orb.C_lmo.copy()
    orbitals[:, :2] = orbitals[:, :2] @ np.array([[1., -1.], [1., 1.]])/np.sqrt(2.)
    saddle = CPUUDLPNO(stable.mf, reference='rohf', c_lmo=orbitals, triples=None, **opts)
    saddle.kernel()
    for obj, negatives in ((stable, 0), (saddle, 1)):
        method = obj.nuc_grad_method()
        method.kernel([0])
        info = method.diagnostics['boys_domo']
        assert info['stationary_residual'] < 1.e-8
        assert info['negative_modes'] == negatives
        assert (info['mode_curvature'] < 0.) == bool(negatives)
