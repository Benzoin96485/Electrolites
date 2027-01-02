"""Full-response LR-C-PCM gradients and spin-resolved relaxed populations."""
from copy import copy
from functools import partial
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.solvent.pcm import PCM

from benchmarks.tda_cpcm import ATOMS
from benchmarks.td_cpcm import PARTITIONS, benchmark, field_checks
from benchmarks.td_cpcm_orca import ARCHIVE, FIELDS, GRADIENTS, compare, field_error, field_inputs, inputs
from benchmarks.triplet_cpcm import differences, solve
from benchmarks.triplet_fd import _match
from electrolites import _tda_cpcm, excited_population, td_cpcm, tda_hessian, triplet_grad


@pytest.fixture
def water():
    return gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)


@pytest.mark.parametrize('method', ['hf', 'pbe', 'pbe0'])
def test_native_singlet(water, method):
    """Check PySCF's iterative TDHF, squared Casida and hybrid TDDFT solvers."""
    mf = (scf.RHF(water) if method == 'hf' else dft.RKS(water, xc=method)).PCM()
    if method != 'hf':
        mf.grids.level = 0
        mf.small_rho_cutoff = 0.
    mf.with_solvent.set(lebedev_order=11, eps=80.151, surface_discretization_method='ISWIG')
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    td = (mf.TDHF if method == 'hf' else mf.TDDFT)(equilibrium_solvation=False)
    td.with_solvent.eps = 1.3328**2
    td.with_solvent.build()
    td.set(nstates=3, singlet=True, conv_tol=1.e-8, lindep=1.e-16, max_cycle=200).run()
    r = td_cpcm.analyze(td)
    dense = td_cpcm.analyze(solve(water, method=method, singlet=True, level=0))
    for key in ('energy', 'gradient', 'density'):
        np.testing.assert_allclose(r[key], dense[key], atol=1.e-7, rtol=0.)


def test_iterative_displacements():
    study = benchmark('water-hf-s1-opt', level=0, iterative=True, roots=3)
    assert len(study['roots']) == 3 and study['iterative']
    check, = study['checks']
    assert check['min_overlap'] > .999 and abs(check['error']) < 2.e-8
    with pytest.raises(ValueError):
        benchmark('water-hf-s2-opt', roots=1)


@pytest.mark.parametrize('method,eq,state,surface', [
    ('hf', False, 1, 'ISWIG'), ('hf', True, 2, 'ISWIG'), ('vwn', False, 1, 'SWIG'),
    ('pbe', True, 1, 'ISWIG'), ('pbe0', False, 2, 'ISWIG'), ('cam', True, 1, 'ISWIG'),
    ('tpss', False, 1, 'ISWIG'), ('tpssh', True, 1, 'SWIG'),
])
def test_singlet_derivatives(water, method, eq, state, surface):
    solver = partial(solve, method=method, singlet=True, equilibrium=eq, level=0, surface=surface)
    td = solver(water)
    r = td_cpcm.analyze(td, state)
    assert r['spin'] == 'singlet' and not r['tda'] and r['backend'] == 'cpu'
    assert np.linalg.norm(td.xy[state-1][1]) > 1.e-4
    assert max(r['root_residual'], r['orbital_residual']) < 1.e-8
    assert abs(r['gradient'].sum(axis=0)).max() < 1.e-9
    d = r['cpcm']
    assert d['coupling'] < -1.e-6 and d['equilibrium'] == eq
    assert d['transition_eps'] == (80.151 if eq else 1.3328**2)
    np.testing.assert_allclose(d['potential_gradient']+d['matrix_gradient'], d['gradient'], atol=1.e-12)
    np.testing.assert_allclose(d['ground_gradient']+d['difference_gradient']+d['transition_gradient'],
                               d['gradient'], rtol=0., atol=1.e-12)
    # This second HF root has appreciable higher-order curvature.
    step = .00025 if (method, state) == ('hf', 2) else .001
    checks = differences(td, r, solver, fd='direction', field=True, step=step)
    for row in checks:
        assert row['min_overlap'] > .999 and len(row['slopes']) == 2
        assert abs(row['error']) < 2.e-8, row


@pytest.mark.parametrize('eq,surface', [(False, 'ISWIG'), (True, 'SWIG')])
def test_transition_surface(water, eq, surface):
    """Independently differentiate the static cross term and singlet quadratic term."""
    td = solve(water, 'pbe0', singlet=True, equilibrium=eq, surface=surface, level=0)
    pcm = td_cpcm.analyze(td)['cpcm']
    dm = excited_population.densities(td, relaxed=True)
    d = dm['ground'].sum(axis=0)
    r = dm['relaxed'].sum(axis=0)-d
    t = dm['transition'].sum(axis=0)
    t = .5*(t+t.T)
    assert abs(pcm['transition_gradient']).max() > 1.e-5

    def cavity(mol, eps):
        return PCM(mol).set(eps=eps, lebedev_order=11, surface_discretization_method=surface)

    static = cavity(water, pcm['eps'])

    def grad(density):
        static._get_vind(density)
        return static.grad(density)

    np.testing.assert_allclose(grad(d), pcm['ground_gradient'], rtol=0., atol=1.e-9)
    np.testing.assert_allclose(.5*(grad(d+r)-grad(d-r)), pcm['difference_gradient'], rtol=0., atol=1.e-9)

    def coupling(x):
        displaced = water.set_geom_(x, unit='Bohr', inplace=False)
        model = cavity(displaced, pcm['transition_eps'])
        # E(D+T)+E(D-T)-2E(D) removes the static potential, its nuclear
        # term and the factor 1/2. The spin-summed T already contains X+Y.
        return sum(c*model.kernel(d+f*t)[0] for c, f in ((1, 1), (1, -1), (-2, 0)))

    x = water.atom_coords()
    assert coupling(x) == pytest.approx(pcm['coupling'], rel=0., abs=1.e-11)
    u = np.random.default_rng(234).normal(size=x.shape)
    u /= np.linalg.norm(u)
    a, b = [(coupling(x+h*u)-coupling(x-h*u))/(2*h) for h in (.0004, .0002)]
    assert abs((u*pcm['transition_gradient']).sum()-(4*b-a)/3) < 1.e-9


@pytest.mark.parametrize('singlet,tda', [(True, False), (True, True), (False, False), (False, True)])
def test_relaxed_charges(water, singlet, tda, monkeypatch):
    solver = partial(solve, singlet=singlet, tda=tda, optical=2.18)
    td = solver(water)
    r = td_cpcm.analyze(td)
    if tda:
        np.testing.assert_allclose(tda_hessian.gradient(td), r['gradient'], atol=1.e-9, rtol=0.)
    if not singlet:
        old = triplet_grad.analyze(td)
        for key in ('gradient', 'density', 'difference'):
            np.testing.assert_allclose(old[key], r[key], atol=1.e-11, rtol=0.)
        assert not np.any(r['cpcm']['transition_gradient']) and r['cpcm']['coupling'] == 0.
    # Neither nuclear gradients nor first derivatives of the surface are
    # required for an AO population analysis.
    def forbidden(*args, **kwargs):
        pytest.fail('unexpected gradient in population calculation')

    monkeypatch.setattr(_tda_cpcm.Field, 'first', forbidden)
    monkeypatch.setattr(triplet_grad, '_contract', forbidden)
    fixed = excited_population.densities(td)
    d = excited_population.densities(td, relaxed=True)
    for key in ('ground', 'attachment', 'detachment', 'transition', 'unrelaxed'):
        np.testing.assert_array_equal(fixed[key], d[key])
    np.testing.assert_allclose(d['relaxed'].sum(axis=0), r['density'], rtol=0., atol=1.e-11)
    np.testing.assert_allclose(d['orbital_response'][0], d['orbital_response'][1], rtol=0., atol=1.e-13)
    assert np.linalg.norm(d['orbital_response']) > 1.e-3
    np.testing.assert_allclose(np.einsum('sij,ij->s', d['relaxed'], td._scf.get_ovlp()),
                               water.nelec, atol=1.e-10, rtol=0.)
    pops = excited_population.analyze(td, relaxed=True, methods=PARTITIONS, level=2)
    for key in PARTITIONS:
        p = pops[key]
        assert abs(p['charges'].sum()) < (2.e-5 if key == 'hirshfeld' else 1.e-10)
        assert not np.any(p['orbital_response_spin'])
        np.testing.assert_allclose(p['delta_charges'], p['charges']-p['ground_charges'], atol=1.e-12)
        np.testing.assert_allclose(p['delta_charges'], p['detachment']-p['attachment']
                                   + p['orbital_response_charges'], atol=1.e-12)
    checks = field_checks(td, 1, solver, pops, optical=r['cpcm']['coupling'])
    assert [row['direction'] for row in checks] == [*PARTITIONS, 'optical']
    for row in checks:
        assert row['min_overlap'] > .9999
        assert abs(row['error']) < 2.e-8, row


def test_dielectric_limits(water):
    bare = solve(water, singlet=True, eps=None)
    unsolvated = excited_population.densities(bare, relaxed=True)['relaxed']
    limit = solve(water, singlet=True, eps=1., optical=1.)
    r = td_cpcm.analyze(limit)
    assert not np.any(r['cpcm']['gradient'])
    np.testing.assert_allclose(r['density'], unsolvated.sum(axis=0), atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(r['gradient'], bare.nuc_grad_method().kernel(state=1), atol=2.e-7, rtol=0.)
    eq = td_cpcm.analyze(solve(water, singlet=True, equilibrium=True))
    same = td_cpcm.analyze(solve(water, singlet=True, optical=80.151))
    fast = td_cpcm.analyze(solve(water, singlet=True))
    inactive = td_cpcm.analyze(solve(water, singlet=True, optical=1.))
    for key in ('gradient', 'energy', 'density'):
        np.testing.assert_allclose(eq[key], same[key], atol=1.e-10, rtol=0.)
        assert np.max(abs(eq[key]-fast[key])) > 1.e-5
    assert abs(inactive['cpcm']['gradient']).max() > 1.e-4
    assert not np.any(inactive['cpcm']['transition_gradient'])
    with pytest.raises(NotImplementedError, match='LR-C-PCM'):
        td_cpcm.kernel(bare)


def test_solvated_frozen_root(water):
    mf = solve(water, singlet=True)._scf
    td = mf.TDA().set(frozen=1, nstates=2, lindep=1.e-16, conv_tol=1.e-9).run()
    assert excited_population.densities(td)['weight'] == pytest.approx(1.)
    with pytest.raises(NotImplementedError, match='frozen'):
        td_cpcm.kernel(td)
    roots = excited_population.solve_window(mf.TDA().set(nstates=2), orbwin=(1, -1, -1, -1))
    a = excited_population.densities(td, relaxed=True)
    b = excited_population.densities(roots, relaxed=True)
    np.testing.assert_allclose(a['relaxed'], b['relaxed'], atol=1.e-8, rtol=0.)
    assert a['window']['occupied'] == roots.occupied


def test_unrestricted_reference():
    mol = gto.M(atom=ATOMS['water'], basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).PCM()
    mf.with_solvent.set(lebedev_order=11, eps=80.151, surface_discretization_method='ISWIG')
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-9)
    td = mf.TDA().set(nstates=1, conv_tol=1.e-8, lindep=1.e-16).run()
    assert excited_population.densities(td)['weight'] == pytest.approx(1.)
    assert excited_population.densities(td, relaxed=True)['root_residual'] < 1.e-6
    with pytest.raises(NotImplementedError, match='restricted'):
        td_cpcm.kernel(td)


def test_grid_root_and_guards(water, monkeypatch):
    td = solve(water, 'pbe0', level=0, singlet=True)
    mf, target = td._scf, td.with_solvent
    q = mf.with_solvent._intermediates['q'].copy()
    old = td_cpcm.analyze(td)
    assert abs(old['grid_gradient']).max() > 1.e-5
    fixed = td_cpcm.kernel(td, grid_response=False)
    np.testing.assert_allclose(old['gradient'], fixed+old['grid_gradient'], atol=1.e-10, rtol=0.)
    swapped = copy(td)
    swapped.xy, swapped.e = list(td.xy), td.e.copy()
    swapped.xy[:2] = td.xy[1], tuple(-x for x in td.xy[0])
    swapped.e[:2] = td.e[1::-1]
    k, overlap = _match(td, 1, swapped)
    assert k == 1 and overlap > .999999
    other = td_cpcm.analyze(swapped, k+1)
    for key in ('gradient', 'density'):
        np.testing.assert_allclose(old[key], other[key], atol=1.e-11, rtol=0.)
    assert td._scf is mf and td.with_solvent is target
    np.testing.assert_array_equal(mf.with_solvent._intermediates['q'], q)
    with pytest.raises(NotImplementedError, match='triplet'):
        triplet_grad.kernel(td)
    with pytest.raises(NotImplementedError, match='Tamm-Dancoff'):
        tda_hessian.kernel(td)
    with pytest.raises(MemoryError, match='workspace'):
        td_cpcm.analyze(td, max_memory=1.)
    for state in (0, -1, 1.5, True, len(td.xy)+1):
        for driver in (td_cpcm.kernel, partial(excited_population.densities, relaxed=True)):
            with pytest.raises(ValueError):
                driver(td, state)
    for obj, key, value, error in (
        (td, 'wfnsym', 'A1', NotImplementedError),
        (td, 'e', np.full_like(td.e, td.e[0]), NotImplementedError),
        (td, 'converged', [False]*len(td.xy), ValueError),
        (mf, 'converged', False, ValueError), (target, 'eps', 3., ValueError),
        (target, 'method', 'IEF-PCM', NotImplementedError),
        (mf.with_solvent, 'frozen', True, NotImplementedError),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            for driver in (td_cpcm.kernel, partial(excited_population.densities, relaxed=True)):
                with pytest.raises(error):
                    driver(td)
    target.eps = 30.
    target.build()
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        td_cpcm.kernel(td)
    mf.with_solvent.eps = 2.
    mf.with_solvent.build()
    with pytest.raises(ValueError, match='stale static'):
        excited_population.densities(td, relaxed=True)


def test_fixed_quadrature(water, monkeypatch):
    """Keep only the DFT quadrature fixed on displacement. The cavity moves."""
    from pyscf.dft.gen_grid import Grids

    solver = partial(solve, method='pbe0', level=0, singlet=True)
    td = solver(water)
    r = td_cpcm.analyze(td, grid_response=False)
    grid = td._scf.grids

    def fixed(self, *args, **kwargs):
        self.coords, self.weights = grid.coords.copy(), grid.weights.copy()
        self.screen_index = self.non0tab = None
        return self

    monkeypatch.setattr(Grids, 'build', fixed)
    row, = differences(td, r, solver)
    assert row['min_overlap'] > .999 and abs(row['error']) < 1.e-8


def test_orca_archive():
    data = json.loads(ARCHIVE.read_text())
    assert data['program'] == 'ORCA 7.0.0'
    cases = data['cases']
    old = json.loads(GRADIENTS.read_text())['cases']
    assert len(cases) == len(list(inputs())) == 15
    for name, deck in inputs():
        row = cases[name]
        assert ' UPop True' in deck and ' EnGrad' in deck
        assert row['points'] == 238 and row['gap'] > .01 and row['weight'] > .9
        if name in old:
            np.testing.assert_allclose(row['gradient'], old[name]['gradient'], atol=1.e-9, rtol=0.)
        for method in ('mulliken', 'lowdin'):
            a, b = (np.array(row[k][method]) for k in ('relaxed', 'unrelaxed'))
            assert abs(a.sum()) < 2.e-6 and abs(b.sum()) < 2.e-6
            assert abs(a-b).max() > .01
        if name.endswith('-eq'):
            optical = cases[name[:-2]+'opt']
            diff = abs(np.array(row['dipole'])-optical['dipole']).max()
            if '-t' in name:
                assert diff < 1.e-8 and row['relaxed'] == optical['relaxed']
            else:
                assert diff > .01


def test_orca_field_controls():
    data = json.loads(ARCHIVE.read_text())
    assert tuple(data['field_z']) == FIELDS and len(list(field_inputs())) == 35
    rows = data['probes']
    assert len(rows) == 8
    for key, row in rows.items():
        if key in data['cases']:
            assert row['dipole_z'] == data['cases'][key]['dipole'][2]
        if key.startswith('hf'):
            assert abs(field_error(row)) < 3.e-8
    base, td, z, both = [rows['pbe0-s1-eq'+suffix] for suffix in ('', '-td', '-z', '-td-z')]
    assert base['grids'] == z['grids'] == [32863, 4657]
    assert td['grids'] == both['grids'] == [32863, 32863]
    # Refining the orbital adjoint alone leaves the excitation energy fixed.
    for a, b in ((base, z), (td, both)):
        np.testing.assert_allclose(a['energies'], b['energies'], rtol=0., atol=2.e-10)
    assert min(abs(field_error(base)), abs(field_error(z))) > 2.e-5
    assert abs(field_error(td)) < 1.e-6 and abs(field_error(both)) < 3.e-8


@pytest.mark.parametrize('case', ['hf-s1-opt', 'hf-s2-eq', 'hf-t1-tda', 'pbe0-s1-opt'])
def test_orca_comparison(case):
    row = compare(case, json.loads(ARCHIVE.read_text())['cases'][case])
    # Same angular count, distinct retained surfaces in ORCA and PySCF.
    # Tighter single-discretization derivatives are tested above.
    assert max(abs(row['energy']), abs(row['excitation'])) < 2.e-4
    assert row['gradient'] < 1.e-4 and row['dipole'] < 6.e-4
    for method in ('mulliken', 'lowdin'):
        for form in ('ground', 'relaxed', 'unrelaxed'):
            assert row[form+'_'+method] < 4.e-4
