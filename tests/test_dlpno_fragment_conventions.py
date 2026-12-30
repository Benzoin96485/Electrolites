"""Explicit closed-shell MP2 convention, projections and native controls."""
import numpy as np
import pytest
from pyscf import scf

from benchmarks.dlpno_fragment_gradient import differences, problem, solve, topology
from electrolites.dlpno.fragments import level_options
from electrolites.dlpno.reference_cpu import CPUDLPNO


@pytest.mark.parametrize('level,do,cut', [('loose', .02, 1e-7), ('normal', .01, 1e-8),
                                          ('tight', .005, 1e-9), ('very_tight', .0025, 1e-10)])
def test_preset_resolution(level, do, cut):
    options = level_options(level, {}, 'gross_unordered')
    assert options['T_CUT_DO'] == do
    assert options['T_CUT_PNO_MP2'] == cut
    assert options['MIN_PNOS'] == options['T_CUT_PNO_DIAG_SCALE'] == 1.
    assert options['T_CUT_TRACE_MP2'] == options['T_CUT_ENERGY_MP2'] == 0.
    assert options['T_CUT_PAIRS_MP2'] == 0.
    assert level_options('normal', {}, 'default')['T_CUT_PNO_MP2'] == 3.33e-9


def test_reject_unsupported_combinations_before_evaluation():
    m, opts = problem('gross')
    mf = scf.RHF(m)
    with pytest.raises(ValueError, match='mp2_convention'):
        CPUDLPNO(mf, mp2_convention='auto')
    with pytest.raises(ValueError, match='requires fragments'):
        CPUDLPNO(mf, mp2_convention='gross_unordered')
    with pytest.raises(ValueError, match='iterative'):
        CPUDLPNO(mf, ORCA_COMPAT=True, **opts)
    d = CPUDLPNO(mf, triples=None, **opts)
    with pytest.raises(NotImplementedError, match='standalone RHF'):
        d.kernel()
    d.stop_after = 'mp2'
    d.fragment_plan.restrict_doubles()
    with pytest.raises(NotImplementedError, match='standalone RHF'):
        d.kernel()


def test_local_cut_override_and_crude_elimination():
    m, opts = problem('gross')
    opts['T_CUT_PNO_MP2'] = 1e-7
    opts['pair_levels'] = dict(opts['pair_levels'])
    opts['pair_levels'][0, 1] = dict(pno='tight', T_CUT_PNO_MP2=1e-10)
    opts['pair_levels'][1, 2] = dict(T_CUT_PAIRS_MP2=1.)
    s = solve(m, opts)
    plan = s.fragment_plan
    assert plan.needs_crude_energies()
    assert plan.options['tight']['T_CUT_PNO_MP2'] == 1e-7
    assert plan.options[plan.levels[0, 1]]['T_CUT_PNO_MP2'] == 1e-10
    assert plan.pair_terms['sc_lmp2'][1, 2] < 0.
    d = s.nuc_grad_method()
    d.kernel([2])
    expected = d.fragment_gradients.pair_terms['sc_lmp2'][1, 2, 0, 0]
    assert abs(expected) > 1e-8
    direction = np.zeros((m.natm, 3))
    direction[2, 0] = 1.
    for _, _, terms in differences(s, opts, direction, [2e-4]):
        assert abs(terms['sc_lmp2'][1, 2]-expected) < 2e-10


def test_unordered_density_projector_from_semicanonical_amplitudes():
    mol, opts = problem('gross')
    s = solve(mol, opts)
    c = s.orb.C_lmo
    gross = np.stack([np.sum(c[i:j]*(s.orb.S[i:j] @ c), axis=0)
                      for i, j in mol.aoslice_by_atom()[:, 2:]])
    np.testing.assert_allclose(s.mkn, gross, rtol=0., atol=5e-15)
    # Pinski & Neese 2019 Eqs. 4, 6 and 9. Use the actual eigenvectors
    # and nominal cut, independently of the ordered PNO selection routine.
    for p, (i, j) in enumerate(s.pl.pairs):
        x, _, _, t = s._K_pao(p)
        contravariant = (4*t-2*t.T)/(1+int(i == j))
        density = t.T @ contravariant + t @ contravariant.T
        values, vecs = np.linalg.eigh(density)
        nominal = s.fragment_plan.pair_options[p]['T_CUT_PNO_MP2']
        target = x @ vecs[:, values >= nominal]
        assert target.shape == s.X[p].shape
        overlap = s.orb.S_pao[np.ix_(s.pao[p], s.pao[p])]
        rotation = target.T @ overlap @ s.X[p]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(rotation.shape[1]),
                                   atol=1e-8, rtol=0.)


@pytest.mark.parametrize('case', ['trimer', 'gross', 'ccsd'])
def test_checkpointed_pnos_use_pair_specific_effective_cuts(case):
    from electrolites.dlpno.parallel_local_gpu import prepare_local_task

    mol, opts = problem(case)
    s = solve(mol, opts, ccsd=case == 'ccsd')
    expected = s.nuc_grad_method(method='adjoint').kernel([1])
    g = s.nuc_grad_method(method='adjoint', checkpoint_pnos=True)
    np.testing.assert_allclose(g.kernel([1]), expected, rtol=0., atol=2e-10)
    assert g.diagnostics['amplitudes']['mp2_pno_checkpoints']['count'] > 0
    # The detached worker path must not ship the full mutable plan.
    spec, _ = prepare_local_task(s, 'pno', range(len(s.pl)), backend='numpy')
    for p, view in spec['views']:
        got = tuple(view.opt['T_CUT_'+name+'_MP2'] for name in ('PNO', 'TRACE', 'ENERGY'))
        assert got == s.fragment_plan.pno_cuts(p)


@pytest.mark.parametrize('driver', ['cpu', 'gpu'])
@pytest.mark.parametrize('case,energy,g1,pnos,naux', [
    ('gross', -3.434762253292, [.002414720662, .005387865838, .015216472694], 15.75, 63.),
    ('helium', -5.162093478771, [.011303139279, -.005147757201, .009674097238], 12.25, 36.),
])
def test_mixed_gradient_and_native_controls(case, energy, g1, pnos, naux, driver):
    # Regenerate the native numbers with benchmarks.dlpno_fragment_conventions.
    gpu = driver == 'gpu'
    if gpu:
        cp = pytest.importorskip('cupy')
        if not cp.is_available():
            pytest.skip('CUDA device required')
        pytest.importorskip('gpu4pyscf')
    m, opts = problem(case)
    obj = solve(m, opts, driver=driver)
    s = getattr(obj, 'solver', obj)
    sig = topology(s)
    assert not sig['crude'] and len(sig['distant']) == 1
    ids = [p for p, (i, j) in enumerate(s.pl.pairs) if i <= j]
    assert np.mean([len(s.ribfs[p]) for p in ids]) == naux
    assert np.mean([s.X[p].shape[1] for p in ids]) == pnos
    assert abs(s.e['tot']-energy) < 2e-9
    kwargs = dict(backend='cupy' if gpu else 'numpy')
    direct = obj.nuc_grad_method(**kwargs)
    gd = direct.kernel([1])
    assert not direct.fragment_gradients.pair_terms['sc_lmp2'].any()
    ga = obj.nuc_grad_method(method='adjoint', ri_backend='gpu' if gpu else 'cpu',
                            **kwargs).kernel([1])
    np.testing.assert_allclose(gd, ga, atol=1e-9, rtol=0.)
    np.testing.assert_allclose(gd[0], g1, atol=2e-8, rtol=0.)
    direction = np.zeros((m.natm, 3))
    direction[1, 2] = 1.
    errors = [fd-gd[0, 2] for _, fd, _ in differences(s, opts, direction, [4e-4, 2e-4])]
    assert abs((4*errors[1]-errors[0])/3) < 4e-9
    if gpu:
        from electrolites.dlpno_mp2 import DLPNO_MP2
        with pytest.raises(NotImplementedError, match='standalone RHF'):
            DLPNO_MP2(scf.UHF(m).run(), **opts)
