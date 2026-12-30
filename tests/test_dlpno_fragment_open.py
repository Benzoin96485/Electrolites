"""Fixed-branch high-spin fragment gradients and selection guards."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, STRESS, TAIL, topology
from benchmarks.dlpno_fragment_open import differences, orbitals, problem, solve
from electrolites.dlpno.reference_cpu import CPUUDLPNO, dipole_pair_energies


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')


def _weights(s):
    raw, _ = dipole_pair_energies(s.orb, s.doi_iu, s.opt['T_CUT_DO_PRE'], s.opt['S_CUT'],
                                  s.bf_atom, s.atom_bfs)
    expected = 0.
    factors = []
    for i, j in topology(s)['distant']:
        # Explicit spin counts at long range, one contribution per
        # unordered pair. The underlying spatial kernel counts four.
        factor = (1 + int(i < s.nda)) * (1 + int(j < s.nda)) / 4
        factors.append(factor)
        expected += raw[i, j]*factor
    assert expected == pytest.approx(s.e['dipole'], abs=1e-11, rel=0.)
    return factors


@pytest.mark.parametrize('case,kind,fock', [
    ('doublet', 'rohf', 'average'),
    ('triplet', 'qro', 'spin_blocks'),
    ('nh2', 'qro', 'spin_blocks'),
])
def test_open_fragment_mp2(case, kind, fock):
    m, opts = problem(case)
    opts.update(qro_fock=fock)
    s = solve(m, opts, kind=kind)
    signature = topology(s)
    ledger = {k: v.copy() for k, v in s.fragment_plan.pair_terms.items()}
    weights = _weights(s)
    assert .5 in weights
    if case == 'triplet':
        assert .25 in weights
    else:
        assert abs(s.e['sc_lmp2']) > 1e-8
    if case == 'nh2':
        assert s.ncore == 1
    assert len(set(signature['ranks'])) > 1
    assert abs(s.e['pno_trunc']) > 1e-9
    assert signature['links']
    dense = s.nuc_grad_method()
    g = dense.kernel()
    assert abs(dense.energy-s.e['tot']) < 1e-10
    assert dense.diagnostics['fragments']['max_energy_error'] < 1e-10
    assert np.max(abs(g.sum(axis=0))) < 1e-8
    local = s.nuc_grad_method(integral_backend='local', ri_backend='cpu')
    sub = [m.natm-1, 1]
    np.testing.assert_allclose(local.kernel(sub), g[sub], atol=2e-9, rtol=0.)
    assert topology(s) == signature
    for key, values in ledger.items():
        np.testing.assert_array_equal(s.fragment_plan.pair_terms[key], values)
    direction = np.random.default_rng(344).normal(size=g.shape)
    direction /= np.linalg.norm(direction)
    for _, fd in differences(s, opts, direction, [4e-4, 2e-4], kind=kind):
        assert abs(fd['tot']-np.sum(g*direction)) < 2e-8


def test_fragment_parent_and_coupling_guards():
    m, opts = problem('doublet')
    s = solve(m, opts)
    method = s.nuc_grad_method()
    method.kernel([0])
    with pytest.raises(NotImplementedError, match='fragment'):
        method.replay(fixed_pnos=True)
    # Keep the total unchanged to test the per-entry guard independently.
    tail = s.fragment_plan.pair_terms['dipole']
    tail[0, 2] -= 1.e-4
    tail[1, 2] += 1.e-4
    with pytest.raises(RuntimeError, match='fragment energies'):
        method.kernel([0])
    assert method.de is method.energy is None
    tail[0, 2] += 1.e-4
    tail[1, 2] -= 1.e-4
    s.Fa_lmo[:] = 0.
    with pytest.raises(RuntimeError, match='spin coupling'):
        method.kernel([0])


def test_uniform_rules_and_saddle_free_localization():
    m, opts = problem('doublet')
    opts['pair_levels'] = {}
    s = solve(m, opts)
    plain = CPUUDLPNO(s.mf, reference='rohf', triples=None, ensure_minimum=True,
                      **{k: v for k, v in opts.items() if k not in ('fragments', 'pair_levels')})
    plain.stop_after = 'mp2'
    plain.kernel()
    assert plain.localization_info['domo']['scaled_curvature'] > 0.
    assert s.e['tot'] == pytest.approx(plain.e['tot'], abs=1e-10, rel=0.)
    np.testing.assert_allclose(s.Gradients().kernel(), plain.Gradients().kernel(),
                               atol=2e-9, rtol=0.)


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
@pytest.mark.parametrize('tail', [True, False])
def test_only_somo_diagonals(driver, tail):
    if driver == 'gpu':
        _device()
    # A heteronuclear pair avoids the equivalent PAO pivots of H₂.
    m = gto.M(atom='H 0 0 0; He .3 .44 2.7', spin=2, charge=1, basis='def2-svp', verbose=0)
    level = TAIL if tail else dict(T_CUT_PAIRS_MP2=.5)
    opts = dict(STRESS, **CONVERGENCE, fragments=[[0], [1]], pair_levels={(0, 1): level},
                qro_fock='average', auxbasis='def2-svp-ri')
    obj = solve(m, opts, driver=driver)
    s = getattr(obj, 'solver', obj)
    assert s.sop == []
    assert s.e['lmp2_iter'] == 0.
    assert s.e['lmp2'] == s.e['dipole' if tail else 'sc_lmp2']
    assert abs(s.e['lmp2']) > 1e-8
    if tail:
        assert _weights(s) == [.25]
    method = obj.nuc_grad_method(ri_backend=driver, backend='cupy' if driver == 'gpu' else 'numpy')
    g = method.kernel([1])
    direction = np.zeros((2, 3))
    direction[1, 2] = 1.
    (_, fd), = differences(obj, opts, direction, [2e-4], driver=driver)
    assert abs(fd['lmp2']) > 1e-8
    assert abs(g[0, 2]-fd['tot']) < 2e-8


@pytest.mark.parametrize('kind', ['rohf', 'qro'])
def test_gpu_global_singles(kind):
    _device()
    case = 'doublet' if kind == 'rohf' else 'triplet'
    m, opts = problem(case)
    opts.update(qro_fock='average' if kind == 'rohf' else 'spin_blocks')
    cpu = solve(m, opts, kind=kind)
    gpu = solve(m, opts, kind=kind, driver='gpu', singles=True)
    assert topology(cpu) == topology(gpu.solver)
    ledger = gpu.fragment_energies
    assert ledger.singles == gpu.e['singles']
    assert ledger.e_tot == pytest.approx(gpu.e_tot, abs=1e-11, rel=0.)
    for key, terms in ledger.pair_terms.items():
        np.testing.assert_allclose(terms, cpu.fragment_plan.pair_terms[key], atol=2e-10, rtol=0.)
    g = gpu.nuc_grad_method(ri_backend='gpu', backend='cupy').kernel()
    gd = cpu.nuc_grad_method().kernel()
    direction = np.random.default_rng(344).normal(size=g.shape)
    direction /= np.linalg.norm(direction)
    (_, fd), = differences(gpu, opts, direction, [2e-4], driver='gpu', singles=True, kind=kind)
    assert abs(fd['singles']) > 1e-9
    assert abs(np.sum((g-gd)*direction)-fd['singles']) < 2e-8
    assert abs(np.sum(g*direction)-fd['tot']) < 2e-8


@pytest.mark.parametrize('kind', ['rohf', 'qro'])
def test_gpu_scf_held_by_direct_solver(kind):
    _device()
    import cupy as cp
    from electrolites.dlpno.uhf import UDLPNO

    # The public driver converts its SCF object for the solver. Exercise
    # the direct path with a real GPU reference throughout the calculation.
    m, opts = problem('doublet')
    opts['qro_fock'] = 'average' if kind == 'rohf' else 'spin_blocks'
    mf = (scf.ROHF if kind == 'rohf' else scf.UHF)(m).to_gpu()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=100)
    assert mf.converged
    host = mf.to_cpu()
    cl = orbitals(host, kind, opts, None)
    kw = dict(opts, c_lmo=cl, triples=None, reference=kind)
    cpu = CPUUDLPNO(host, **kw)
    gpu = UDLPNO(mf, **kw)
    for s in (cpu, gpu):
        s.stop_after = 'mp2'
        s.kernel()
    atoms = [m.natm-1, 0]
    g = gpu.nuc_grad_method(backend='cupy', ri_backend='gpu').kernel(atoms)
    assert gpu.mf is mf and isinstance(mf.mo_coeff, cp.ndarray)
    assert gpu.e['tot'] == pytest.approx(cpu.e['tot'], abs=2e-9, rel=0.)
    np.testing.assert_allclose(g, cpu.nuc_grad_method().kernel(atoms), atol=2e-8, rtol=0.)
