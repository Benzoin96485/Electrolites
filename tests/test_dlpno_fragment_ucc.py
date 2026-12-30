"""Relaxed ROHF/QRO fragment CCSD derivatives and branch invariants."""
import numpy as np
import pytest
from pyscf import cc, gto, scf

from benchmarks.dlpno_fragment_gradient import CONVERGENCE, STRESS, TAIL, topology
from benchmarks.dlpno_fragment_open import differences, solve
from benchmarks.dlpno_fragment_ucc import direction, problem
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
