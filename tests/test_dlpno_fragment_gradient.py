"""RHF multi-level DLPNO response against fresh, independently selected energies."""
import numpy as np
import pytest

from benchmarks.dlpno_fragment_gradient import MIX, TAIL, differences, problem, solve, topology


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')


def _gradients(obj, gpu, atoms):
    kwargs = dict(backend='cupy' if gpu else 'numpy')
    direct = obj.nuc_grad_method(**kwargs)
    g = direct.kernel(atmlst=atoms)
    ga = obj.nuc_grad_method(method='adjoint', ri_backend='gpu' if gpu else 'cpu', **kwargs)
    reverse = ga.kernel(atmlst=atoms)
    np.testing.assert_allclose(reverse, g, atol=2e-8, rtol=0.)
    pieces = direct.fragment_gradients
    assert pieces.atmlst == tuple(atoms)
    np.testing.assert_allclose(pieces.total, g, atol=1e-12, rtol=0.)
    for k, block in pieces.pair_terms.items():
        assert not block[np.tril_indices(len(block), -1)].any()
        np.testing.assert_allclose(block.sum(axis=(0, 1)), direct.components[k],
                                   atol=2e-12, rtol=0.)
    return g, pieces


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
def test_trimer_energy_partition_and_two_independent_responses(driver):
    if driver == 'gpu':
        _device()
    m, opts = problem('trimer')
    calc = solve(m, opts, driver=driver)
    s = getattr(calc, 'solver', calc)
    plan = s.fragment_plan
    sig = topology(s)
    assert len(sig['retained']) == 4 and len(sig['distant']) == 1
    assert len(sig['initial']) == 6 and sig['links']
    assert len(set(sig['ranks'])) > 1
    assert len(set(len(a) for a in s.pao)) > 1
    terms = {k: v.copy() for k, v in plan.pair_terms.items()}
    assert all(abs(a.sum()) > 1e-12 for a in terms.values())
    assert all(a[2, 2] == 0. for a in terms.values())
    assert terms['sc_lmp2'][1, 2] and terms['dipole'][0, 2]
    atoms = [4, 1]
    g, pieces = _gradients(calc, driver == 'gpu', atoms)
    assert topology(s) == sig
    for key, matrix in terms.items():
        np.testing.assert_array_equal(plan.pair_terms[key], matrix)
        assert not pieces.pair_terms[key][2, 2].any()

    # The third fragment has its own correlation excluded. Moving it
    # still perturbs orbitals and correlations on the first fragment.
    assert np.max(abs(pieces.pair_terms['lmp2_iter'][0, 0, 0])) > 1e-9
    direction = np.zeros((m.natm, 3))
    direction[1, 2], direction[4, 0] = .8, -.6
    exact = np.sum(g*direction[atoms])
    errors = []
    for _, fd, values in differences(s, opts, direction, [4e-4, 2e-4]):
        errors.append(fd-exact)
        for k, block in pieces.pair_terms.items():
            want = np.einsum('ijax,ax->ij', block, direction[atoms])
            np.testing.assert_allclose(values[k], want, atol=2e-8, rtol=0.)
    assert abs(errors[-1]) < 3e-8
    assert abs((4*errors[1]-errors[0])/3) < 3e-9


@pytest.mark.parametrize('term,rule', [('none', 'hf'), ('dipole', TAIL),
                                       ('sc_lmp2', dict(T_CUT_PAIRS_MP2=1.))])
def test_no_amplitudes_preserves_requested_corrections(term, rule):
    m, opts = problem('trimer')
    opts['pair_levels'] = dict.fromkeys(MIX, 'hf')
    opts['pair_levels'][0, 2] = rule
    s = solve(m, opts)
    assert not len(s.pl)
    g, parts = _gradients(s, False, [1])
    for key, values in parts.pair_terms.items():
        if key == term:
            assert np.max(abs(values[0, 2])) > 1e-10
        else:
            assert not values.any()
    if term == 'none':
        np.testing.assert_allclose(g, s.mf.nuc_grad_method().kernel()[[1]], atol=1e-11, rtol=0.)
    direction = np.zeros((m.natm, 3))
    direction[1, 2] = 1.
    for _, _, terms in differences(s, opts, direction, [1e-4]):
        for key, values in parts.pair_terms.items():
            np.testing.assert_allclose(terms[key], values[:, :, 0, 2], atol=1e-10, rtol=0.)


def test_uniform_and_reversing_labels():
    m, opts = problem('trimer')
    mixed = solve(m, opts)
    rev = dict(opts, fragments=opts['fragments'][::-1],
               pair_levels={(2-i, 2-j): v for (i, j), v in MIX.items()})
    labels = solve(m, rev)
    g1 = mixed.nuc_grad_method()
    g2 = labels.nuc_grad_method()
    np.testing.assert_allclose(g1.kernel([3]), g2.kernel([3]), atol=1e-10, rtol=0.)
    for k, values in g1.fragment_gradients.pair_terms.items():
        other = g2.fragment_gradients.pair_terms[k][::-1, ::-1].swapaxes(0, 1)
        np.testing.assert_allclose(values, other, atol=1e-10, rtol=0.)
    plain = solve(m, dict(opts, pair_levels=None, fragments=None))
    uniform = solve(m, dict(opts, pair_levels=None))
    assert plain.e['tot'] == pytest.approx(uniform.e['tot'], abs=1e-11, rel=0.)
    expected = plain.nuc_grad_method(level='mp2').kernel([3])
    np.testing.assert_allclose(uniform.nuc_grad_method().kernel([3]), expected,
                               atol=1e-10, rtol=0.)


def test_removed_diagonals_and_disconnected_fock_links():
    m, opts = problem('trimer')
    only = dict.fromkeys(MIX, 'hf')
    only[0, 1] = MIX[0, 1]
    isolated = solve(m, dict(opts, pair_levels=only))
    assert len(isolated.pl) == 2
    assert all(i != j for i, j in isolated.pl.pairs)
    _, parts = _gradients(isolated, False, [1])
    assert not np.diagonal(parts.pairs, axis1=0, axis2=1).any()
    assert np.max(abs(parts.pairs[0, 1])) > 1e-8

    mixed = solve(m, opts)
    decoupled = solve(m, dict(opts, F_CUT=1.))
    sig = topology(decoupled)
    for key, value in topology(mixed).items():
        if key == 'links':
            assert value and not sig[key]
        else:
            assert value == sig[key]
    g, _ = _gradients(decoupled, False, [1])
    coupled = mixed.nuc_grad_method().kernel([1])
    assert np.max(abs(g-coupled)) > 1e-8
    direction = np.zeros((m.natm, 3))
    direction[1, 2] = 1.
    for _, fd, _ in differences(decoupled, dict(opts, F_CUT=1.), direction, [1e-4]):
        assert abs(fd-g[0, 2]) < 2e-8


def test_replay_checks_discrete_spaces_and_each_energy_term():
    m, opts = problem('trimer')
    d = solve(m, opts)
    method = d.nuc_grad_method()
    reverse = d.nuc_grad_method(method='adjoint')
    method.kernel([1])
    reverse.kernel([1])
    d.fragment_plan.pair_terms['dipole'][0, 2] += .01
    d.fragment_plan.pair_terms['sc_lmp2'][1, 2] -= .01
    with pytest.raises(RuntimeError, match='fragment energies'):
        method.kernel([1])
    assert method.de is method.fragment_gradients is None
    with pytest.raises(RuntimeError, match='fragment energies'):
        reverse.kernel([1])
    assert reverse.de is None
    d.X[0] = d.X[0][:, 1:]
    with pytest.raises(RuntimeError, match='PNO ranks'):
        method.kernel([1])


def test_uncut_fragment_limit_against_canonical_dfmp2():
    from pyscf import mp, scf

    m, opts = problem('trimer')
    rules = {(0, 0): 'loose', (1, 2): 'tight', (2, 2): 'very_tight'}
    s = solve(m, dict(opts, pair_levels=rules, T_CUT_DO=0., T_CUT_MKN=0.,
                      T_CUT_PNO_MP2=0.))
    assert all(x.shape[1] == m.nao-m.nelectron//2 for x in s.X)
    g, _ = _gradients(s, False, [1])

    def canonical(mf):
        return mp.MP2(mf).density_fit(auxbasis=opts['auxbasis']).run().e_tot

    assert s.e['tot'] == pytest.approx(canonical(s.mf), rel=0., abs=2e-10)
    errors = []
    for h in (4e-4, 2e-4):
        es = []
        for sign in (1, -1):
            xyz = m.atom_coords()
            xyz[1, 2] += sign*h
            mf = scf.RHF(m.copy().set_geom_(xyz, unit='Bohr')).run(
                conv_tol=5e-13, conv_tol_grad=2e-9, max_cycle=100)
            assert mf.converged
            es.append(canonical(mf))
        errors.append((es[0]-es[1])/(2*h)-g[0, 2])
    assert abs(errors[-1]) < 5e-8
    assert abs((4*errors[1]-errors[0])/3) < 3e-9


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
def test_ccsd_two_truncations_coupled_strong_and_weak_pairs(driver):
    if driver == 'gpu':
        _device()
    m, opts = problem('ccsd')
    calc = solve(m, opts, driver=driver, ccsd=True)
    s = getattr(calc, 'solver', calc)
    sig = topology(s)
    assert len(sig['distant']) == 1 and len(sig['retained']) == 7
    assert sum(sig['strong']) == 5
    assert np.all(np.array(sig['mp2_ranks']) > sig['ranks'])
    assert abs(s.e['pno_trunc']) > 1e-6
    original = {k: v.copy() for k, v in s.fragment_plan.pair_terms.items()}
    atoms = [3, 4]
    g, terms = _gradients(calc, driver == 'gpu', atoms)
    assert topology(s) == sig
    for key, matrix in original.items():
        np.testing.assert_array_equal(s.fragment_plan.pair_terms[key], matrix)
    assert np.max(abs(terms.pair_terms['lccsd'][0, 1])) > 1e-8
    assert np.max(abs(terms.pair_terms['weak'][1, 2])) > 1e-8
    assert not terms.pair_terms['lccsd'][1, 2].any()
    assert not terms.pair_terms['weak'][0, 1].any()
    assert not terms.pair_terms['sc_lmp2'].any()
    direction = np.zeros((m.natm, 3))
    direction[3, 1], direction[4, 2] = .6, -.8
    exact = np.sum(g*direction[atoms])
    errors = []
    for _, fd, values in differences(s, opts, direction, [4e-4, 2e-4]):
        errors.append(fd-exact)
        for k, block in terms.pair_terms.items():
            want = np.einsum('ijax,ax->ij', block, direction[atoms])
            np.testing.assert_allclose(values[k], want, atol=3e-8, rtol=0.)
    assert abs(errors[-1]) < 4e-8
    assert abs((4*errors[1]-errors[0])/3) < 4e-9


def test_ccsd_eliminated_pair_and_each_rank_guard():
    m, opts = problem('ccsd')
    levels = dict(opts['pair_levels'])
    levels[0, 2] = dict(T_CUT_PAIRS_MP2=1.)
    opts['pair_levels'] = levels
    s = solve(m, opts, ccsd=True)
    _, terms = _gradients(s, False, [0])
    assert not terms.pair_terms['dipole'].any()
    assert np.max(abs(terms.pair_terms['sc_lmp2'][0, 2])) > 1e-8
    with pytest.raises(NotImplementedError, match='standalone'):
        s.nuc_grad_method(level='mp2')
    s.strong[:] = ~s.strong
    with pytest.raises(RuntimeError, match='strong pair'):
        s.nuc_grad_method().kernel([0])
    s.strong[:] = ~s.strong
    s.X[0] = s.X[0][:, 1:]
    with pytest.raises(RuntimeError, match='CCSD PNO ranks'):
        s.nuc_grad_method().kernel([0])
    s.fragment_plan.mp2_ranks = ()
    with pytest.raises(RuntimeError, match='MP2 PNO ranks'):
        s.nuc_grad_method(method='adjoint').kernel([0])
