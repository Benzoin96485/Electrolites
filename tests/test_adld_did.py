"""LED dispersion tests independent of the solver and the ORCA controls."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import adld
from electrolites.dlpno.fragments import make_plan
from electrolites.dlpno.options import make_options


def checked(x, y, tol=1e-13):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def test_orbital_partition_and_triples():
    """Known gross populations, asymmetric directed pairs and two repeated labels."""
    plan = make_plan(3, make_options(), {}, [[0, 1], [2]], None, None)
    p = np.array([[.7, .1, .05], [.25, .8, .05], [.05, .1, .9]])
    s = SimpleNamespace(fragment_plan=plan, n=3, bf_atom=np.arange(3), mol=None, e={'t': -9.},
                        dip_b=np.zeros((3, 3)), doi_ij=np.zeros((3, 3)), dip_e=np.zeros((3, 3)),
                        orb=SimpleNamespace(C_lmo=np.sqrt(p), S=np.eye(3)))
    plan.led_requested = True
    plan.bind(s)
    i, j = np.array([0, 0, 1, 0, 1, 2]), np.array([2, 1, 2, 0, 1, 2])
    e = -np.array([1., 7., 2., 5., 6., 8.])
    plan._add_pairs('lccsd', i, j, 10*e)
    plan._add_pairs('weak', i[:3], j[:3], e[:3])
    plan.record_triples('t_screened', iter([(0, 1, 2)]), np.array([-3.]))
    plan.record_triples('t0_kept', [(0, 0, 1)], np.array([-7.]))
    plan.record_triples('iterative_correction', [(0, 0, 1)], np.array([1.]))
    strong = SimpleNamespace(interfragment={(0, 2): SimpleNamespace(dispersion=-4.),
                                            (1, 2): SimpleNamespace(dispersion=-6.)})
    args = s, strong, ('weak',)
    half = np.array([5., 8., 13.])/-2  # weak pair (0,1) is intra-fragment
    checked(adld.local_solver(*args, tails='molecule', cutoff=0).atoms, p @ half)
    q = np.array([[.7/.95, .1/.9, 0], [.25/.95, .8/.9, 0], [0, 0, 1.]])
    for population in ('mulliken', 'loewdin'):
        d = adld.local_solver(*args, population=population)
        checked(d.atoms, q @ half)
        checked(d.fragments([[0, 1], [2]]), [[0, -13], [0, 0]])
        checked(adld.local_solver(*args, weak=False).energy, -10)
        d3 = adld.local_solver(*args, population=population, triples='scaled')
        corr = -q @ [50 + (70+10+7+1)/2, 60 + (70+20+7+2)/2, 80 + (10+20+1+2)/2]
        t = -q @ [1+4, 1+2, 1.]
        checked(d.details['correlation'], corr)
        checked(d3.details['triples'], t)
        checked(d3.atoms, d.atoms*(corr + t)/corr)
    for bad in ({'population': 'iao'}, {'tails': 'none'}, {'triples': 'full'},
                {'cutoff': -.1}, {'cutoff': np.nan}, {'cutoff': .95}):
        with pytest.raises(ValueError):
            adld.local_solver(*args, **bad)
    # A removed atom with zero dispersion, correlation and triples has a
    # well-defined zero share, even though the ratio itself would be 0/0.
    s.orb.C_lmo = np.array([[1., 1., 0.], [0., 0., 0.], [0., 0., 1.]])
    unoccupied = adld.local_solver(*args, triples='scaled')
    checked(unoccupied.details['triples'], [-8., 0., -1.])
    checked(unoccupied.atoms[1], 0.)
    with pytest.raises(RuntimeError, match='weak LED'):
        adld.local_solver(*args, expected_weak=np.zeros((2, 2)))
    for _, _, values in plan.orbital_pairs.values():
        values.fill(0.)
    with pytest.raises(ValueError, match='undefined triples'):
        adld.local_solver(*args, triples='scaled')


def three_sites():
    mol = gto.M(atom='He 0 0 0; He 0 0 3; He 0 4 0', basis='def2-svp', verbose=0)
    ovlp = mol.intor_symmetric('int1e_ovlp')
    c = np.zeros((mol.nao, 3))
    for k, ao in enumerate(mol.aoslice_by_atom()[:, 2]):
        c[ao, k] = ovlp[ao, ao]**-.5
    plan = SimpleNamespace(led_requested=True, nfrag=3, lmo_fragments=np.arange(3),
                           orbital_pairs={'weak': (np.array([0]), np.array([2]), np.array([-8.]))})
    s = SimpleNamespace(fragment_plan=plan, n=3, mol=mol, orb=SimpleNamespace(C_lmo=c))
    strong = SimpleNamespace(interfragment={(0, 1): SimpleNamespace(dispersion=-4.),
                                            (1, 2): SimpleNamespace(dispersion=-6.)})
    return s, strong


def test_interaction_density_rules():
    """Three fragments with one s orbital each and known pair contributions."""
    s, strong = three_sites()
    grid = dft.gen_grid.Grids(s.mol).build()
    rho = (s.mol.eval_gto('GTOval', grid.coords) @ s.orb.C_lmo)**2
    args = s, strong, ('weak',), grid.coords
    for kw, x in (({}, [6, 5, 7]), ({'weak': False}, [2, 5, 3]), ({'fragments': (1, 0)}, [2, 2, 0]),
                  ({'fragments': (0, 2)}, [4, 0, 4])):
        d = adld.interaction_density_solver(*args, **kw)
        checked(d, -rho @ x, 1e-12)
        checked(d @ grid.weights, -sum(x), 1e-5)
    for bad in ((0, 0), (0, 3), (-1, 0), (0, .5), (0, True), (0, 1, 2), 1):
        with pytest.raises(ValueError, match='fragment indices'):
            adld.interaction_density_solver(*args, fragments=bad)
    for bad in ([[np.nan, 0, 0]], [[0, 1]], [0, 1, 2]):
        with pytest.raises(ValueError):
            adld.interaction_density_solver(s, strong, (), bad)
    s.fragment_plan.led_requested = False
    with pytest.raises(ValueError, match='request LED'):
        adld.interaction_density_solver(*args)
    with pytest.raises(ValueError, match='led=True'):
        adld.interaction_density(object(), [[0, 0, 0]])


def test_distant_once_with_subsystems_and_omissions():
    # The labels run backwards. Drop (3, 0) by fragment level and (2, 1)
    # by subsystem, despite the nonzero upper and lower entries in dip_e.
    groups = [[3], [2], [1], [0]]
    plan = make_plan(4, make_options(), {}, groups, {(0, 3): 'hf'}, None)
    plan.restrict_doubles([[0], [1, 2], [3]])
    e = -np.array([[0., 1., 2., 8.], [1., 0., 9., 3.], [2., 9., 0., 4.], [8., 3., 4., 0.]])
    s = SimpleNamespace(fragment_plan=plan, n=4, bf_atom=np.arange(4), mol=None,
                        dip_b=np.zeros((4, 4)), doi_ij=np.zeros((4, 4)), dip_e=e,
                        orb=SimpleNamespace(C_lmo=np.eye(4), S=np.eye(4)))
    plan.bind(s)
    assert 'dipole' not in plan.orbital_pairs
    weak = plan.pair_terms['dipole']
    d = SimpleNamespace(solver=s, excitations=SimpleNamespace(interfragment={}), weak=weak)
    a = adld.local(d)
    checked(a.atoms, -np.array([1.5, 2., 3., 3.5]))
    checked(a.fragments(groups), weak)
    checked(adld.local(d, weak=False).atoms, 0.)
    with pytest.raises(ValueError, match='triples'):
        adld.local(d, triples='scaled')
    d.weak = weak.T
    with pytest.raises(RuntimeError, match='weak LED'):
        adld.local(d)


def test_normalized_gaussian_difference_and_cube(tmp_path):
    s, _ = three_sites()
    a = adld.Decomposition(s.mol, np.diag([2., -1., -3.]), 'manual')
    b = adld.Decomposition(s.mol, np.diag([1., -2., -1.]), 'manual')
    d = adld.difference(a, [b])
    grid = dft.gen_grid.Grids(s.mol).build()
    for alpha in (.5, .8):
        checked(adld.density(d, grid.coords, alpha) @ grid.weights, d.energy, 2e-6)
    for bad in (0, -1., np.nan, np.inf):
        with pytest.raises(ValueError, match='alpha'):
            adld.density(d, grid.coords, bad)
    path = tmp_path/'disp.cube'
    vals = adld.write_cube(d, path, nx=45, ny=44, nz=43)
    lines = path.read_text().splitlines()
    step = np.prod([float(lines[3+k].split()[k+1]) for k in range(3)])
    checked(vals.sum()*step, d.energy, 2e-5)
    assert vals.shape == (45, 44, 43)


def test_orca_ao_normalization_and_triples_ratios():
    import json
    from benchmarks.adld_did import DATA
    for case in json.loads(DATA.read_text())['cases'].values():
        p = case['projection']
        checked(p['trace'], case['strong'], 1e-14)
        checked(p['offdiag_max'], 0., 1e-14)
        if 'domo_beta_offdiag' in p:
            assert p['domo_beta_offdiag'] < 1e-8 < p['domo_alpha_offdiag']
            assert p['virtual_alpha_offdiag'] < 1e-8 < p['virtual_beta_offdiag']
        if 'ccsd' in case:
            assert case['ccsd_did_max'] == 0.
            cc = case['ccsd']
            assert abs(case['weak']) > 1e-6
            for scheme in ('mulliken', 'loewdin'):
                d = np.array(cc['disp_'+scheme])
                checked(d.sum(), case['strong'])
                checked(d*case['corr_'+scheme]/cc['corr_'+scheme], case['disp_'+scheme])


def test_host_two_centres_and_cube(tmp_path):
    import json
    from benchmarks.adld_did import DATA, driver, points, relative_error
    case = json.loads(DATA.read_text())['cases']['he2']
    d = driver(case)
    a = adld.local(d)
    checked(a.atoms, case['disp_loewdin'], 1e-10)
    cube = case['cube']
    v = adld.interaction_density(d, points(cube))
    assert relative_error(cube, v, cube['values']) < 1e-4
    text = tmp_path/'did.cube'
    val = adld.write_cube(d, text, nx=32, ny=34, nz=36, fragments=(1, 0))
    assert 'Dispersion interaction density' in text.read_text().splitlines()[0]
    assert val.shape == (32, 34, 36)
    with pytest.raises(TypeError, match='Gaussian'):
        adld.write_cube(d, text, alpha=.8)


def test_qro_orbital_control_keeps_the_occupied_subspace():
    import json
    from benchmarks.adld_did import DATA, beta_core_qro, two_fragment_input
    from electrolites.dlpno.ref_uhf import qro
    case = json.loads(DATA.read_text())['cases']['oh2']
    mf, _, _ = two_fragment_input('H2O-OH', case['input'])
    c, nd, _ = qro(mf)
    q = beta_core_qro(mf).mo_coeff
    spin, _, _ = qro(mf, qro_fock='spin_blocks')
    checked(q[:, :2] @ q[:, :2].T, spin[:, :2] @ spin[:, :2].T, 1e-11)
    from benchmarks.adld_did import driver
    with pytest.raises(ValueError, match='either'):
        driver(case, beta_core=True, qro_fock='spin_blocks')
    for n in mf.mol.nelec:
        checked(c[:, :n] @ c[:, :n].T, q[:, :n] @ q[:, :n].T, 1e-11)
    checked(c[:, nd:], q[:, nd:], 1e-11)
    assert np.linalg.norm(c[:, :2].T @ mf.get_ovlp() @ q[:, 2:nd]) > 1e-4
    fb = mf.get_fock(dm=mf.make_rdm1())[1]
    projected = q[:, :nd].T @ fb @ q[:, :nd]
    checked(projected, np.diag(np.diag(projected)), 1e-11)


def screening_input(spin, term):
    from benchmarks.adld_did import two_fragment_input
    deck = ('* xyz 0 2\nHe(1) 0 0 0\nO(2) 0 0 3\nH(2) 0 0 3.96\n*\n' if spin else
            '* xyz 0 1\nHe(1) 0 0 0\nHe(2) 0 0 3\n*\n')
    mf, groups, opts = two_fragment_input('screening', deck)
    target = dict(dipole=10., sc_lmp2=0., hfld_weak=0.)[term]
    opts.update(T_CUT_PRE=target, T_CUT_DO_IJ=target, T_CUT_PAIRS=1.,
                T_CUT_PAIRS_MP2=float(term == 'sc_lmp2'), LMP2_MODE='iterative')
    return mf, groups, opts


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('term', ['dipole', 'sc_lmp2', 'hfld_weak'])
def test_host_hfld_screening_path(spin, term):
    """Force exactly one screening stage. Both occupations must integrate correctly."""
    from benchmarks.adld_did import host_hfld
    d = host_hfld(*screening_input(spin, term))
    s = d.solver
    energy = d.excitations.dispersion.sum()+d.weak.sum()
    plan = s.fragment_plan
    assert plan.weak_only and energy < -1e-10
    if term == 'dipole':
        i, j = np.triu_indices(s.n, 1)
        f = plan.lmo_fragments
        checked(energy, s.dip_e[i, j][f[i] != f[j]].sum())
    else:
        checked(energy, plan.orbital_pairs[term][2].sum())
    a = adld.local(d)
    checked(a.energy, energy)
    checked(a.atoms[0], .5*energy)
    checked(adld.local(d, weak=False).energy, 0.)
    g = dft.gen_grid.Grids(s.mol)
    g.level = 4
    g.prune = None
    g.build()
    checked(adld.interaction_density(d, g.coords) @ g.weights, energy, 2e-6*abs(energy))


@pytest.fixture
def device():
    cp = pytest.importorskip('cupy')
    try:
        visible = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        visible = 0
    if not visible:
        pytest.skip('no CUDA device')
    return cp


@pytest.mark.parametrize('term', ['mixed', 'dipole', 'sc_lmp2', 'hfld_weak'])
def test_gpu_hfld_screening_path(term, device):
    """Check every fragment pair on the actual public driver, including weak-only results."""
    from benchmarks.hfld_pair_domains import inputs
    from electrolites.hfld import HFLD
    if term == 'mixed':
        mf, groups, _, opts = inputs('he3_one_weak_limit')
    else:
        mf, groups, opts = screening_input(1, term)
    d = HFLD(mf, groups, strong_model='pair_domain', uhf_stability=None, **opts)
    d.kernel()
    a = adld.local(d)
    checked(a.energy, d.e_corr)
    checked(a.fragments(groups), d.dispersion)
    assert a.details['weak'] < -1e-7
    assert bool(d.solver.fragment_plan.weak_only) == (term != 'mixed')
    if term == 'mixed':
        assert a.details['strong'] < -1e-7
    else:
        checked(a.details['strong'], 0.)
    x = device.asarray(mf.mol.atom_coords())
    pairs = [adld.interaction_density(d, x, (j, i))
             for j in range(len(groups)) for i in range(j)]
    checked(sum(pairs).get(), adld.interaction_density(d, x.get()))


@pytest.mark.parametrize('key', ['water', 'oh2', 'hfld', 'toh', 'twater'])
def test_gpu_vs_orca_and_native_sum(key, device):
    import json
    from benchmarks.adld_did import DATA, driver, points, relative_error
    case = json.loads(DATA.read_text())['cases'][key]
    d = driver(case, gpu=True)
    s = d.solver
    p = s.fragment_plan
    a = adld.local(d)
    parts = [np.flatnonzero(p.atom_fragment == i) for i in range(p.nfrag)]
    target = d.led.dispersion if hasattr(d, 'led') else d.dispersion
    checked(a.fragments(parts), target, 1e-11)
    checked(a.details['populations'].sum(axis=0), np.ones(s.n))
    e = a.details['orbital_energies']
    checked(e @ np.diag(s.orb.C_lmo.T @ s.orb.S @ s.orb.C_lmo), a.energy, 1e-11)
    cube = case['cube']
    x = points(cube)
    v = adld.interaction_density(d, x, weak=False)
    checked(adld.interaction_density(d, device.asarray(x), weak=False).get(), v)
    if 'ccsd' not in case:
        for scheme in ('mulliken', 'loewdin'):
            checked(adld.local(d, population=scheme, weak=False).atoms,
                    case['disp_'+scheme], 5e-8 if s.mol.spin else 2e-9)
        relative = relative_error(cube, v, cube['values'])
        assert relative < (.005 if s.mol.spin else 2e-4)
    else:
        assert abs(a.details['weak']) > 1e-6
        t = adld.local(d, triples='scaled')
        checked(t.details['triples'].sum(), s.e['t'], 1e-11)
        assert abs(t.energy-a.energy) > 1e-7


def test_gpu_spin_blocks_and_open_shell_density(device):
    import json
    from benchmarks.adld_did import DATA, driver, points, relative_error
    case = json.loads(DATA.read_text())['cases']['oh2']
    d = driver(case, gpu=True, qro_fock='spin_blocks')
    assert d.solver.qro_fock == 'spin_blocks'
    cube = case['cube']
    v = adld.interaction_density(d, points(cube), weak=False)
    assert relative_error(cube, v, cube['values']) < 2e-4
    assert abs(adld.local(d, weak=False).energy-case['strong']) < 5e-8
