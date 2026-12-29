"""Full X/Y triplets in LR-C-PCM, including independent surface derivatives."""
from copy import copy
from functools import partial
import json

import numpy as np
import pytest
from pyscf import gto
from pyscf.solvent.pcm import PCM

from benchmarks.tda_cpcm import ATOMS
from benchmarks.triplet_cpcm import differences, solve
from benchmarks.triplet_cpcm_orca import (
    ARCHIVE, CASES, CONTROLS, VECTORS, axis_predictions, inputs, predictions, probes, vectors,
)
from benchmarks.triplet_fd import _match
from electrolites import tda_hessian, triplet_grad


@pytest.fixture
def water():
    return gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)


@pytest.mark.parametrize('method,eq,surface,state', [
    ('hf', False, 'ISWIG', 1), ('hf', True, 'SWIG', 2),
    ('vwn', True, 'ISWIG', 1), ('pbe', False, 'ISWIG', 1),
    ('pbe0', True, 'ISWIG', 2), ('cam', False, 'ISWIG', 1),
    ('tpss', True, 'ISWIG', 1), ('tpssh', False, 'SWIG', 1),
])
def test_total_derivatives(water, method, eq, surface, state):
    solver = partial(solve, method=method, equilibrium=eq, surface=surface, level=0)
    td = solver(water)
    assert np.linalg.norm(td.xy[state-1][1]) > 1.e-4
    r = triplet_grad.analyze(td, state, block_size=512)
    assert not r['tda'] and r['backend'] == 'cpu'
    assert r['orbital_residual'] < 1.e-8 and r['root_residual'] < 1.e-8
    assert abs(np.trace(water.intor('int1e_ovlp') @ r['difference'])) < 1.e-10
    assert abs(r['gradient'].sum(axis=0)).max() < 1.e-9
    assert r['cpcm']['equilibrium'] == eq and r['cpcm']['coupling'] == 0.
    assert r['cpcm']['transition_eps'] == (80.151 if eq else 1.3328**2)
    checks = differences(td, r, solver, fd='direction', field=True)
    for row in checks:
        assert row['min_overlap'] > .9999 and len(row['slopes']) == 2
        assert abs(row['error']) < 2.e-8, row
        assert abs(row['slopes'][1]-row['target']) < 5.e-6, row


@pytest.mark.parametrize('method', ['hf', 'pbe0'])
def test_static_and_optical_fields(water, method):
    def run(**kwargs):
        td = solve(water, method, level=0, **kwargs)
        return triplet_grad.analyze(td, block_size=512)

    vacuum = run(eps=None)
    limit = run(eps=1., optical=1.)
    equilibrium = run(equilibrium=True)
    fast = run(optical=1.3328**2)
    none = run(optical=1.)
    for key in ('energy', 'excitation', 'gradient', 'density', 'difference'):
        np.testing.assert_allclose(limit[key], vacuum[key], atol=1.e-9, rtol=0.)
        for other in (fast, none):
            np.testing.assert_allclose(equilibrium[key], other[key], atol=1.e-10, rtol=0.)
    assert 'cpcm' not in vacuum and 'workspace_mb' not in vacuum
    assert limit['cpcm']['ground_energy'] == limit['cpcm']['coupling'] == 0.
    assert not np.any(limit['cpcm']['gradient'])
    assert abs(fast['gradient']-vacuum['gradient']).max() > 1.e-4
    assert abs(fast['cpcm']['gradient']-fast['cpcm']['ground_gradient']).max() > 1.e-4


@pytest.mark.parametrize('surface', ['ISWIG', 'SWIG'])
def test_cavity_terms(water, surface):
    """Differentiate each factor of the scalar PCM functional at fixed densities."""
    td = solve(water, 'pbe0', level=0, surface=surface)
    r = triplet_grad.analyze(td, block_size=512)
    pcm = td._scf.with_solvent.copy()
    pcm._intermediates = dict(pcm._intermediates)
    d, change = td._scf.make_rdm1(), r['difference']
    terms = r['cpcm']
    assert abs(terms['ground_energy']-pcm.e) < 1.e-10

    def derivative(dm):
        pcm._get_vind(dm)
        return pcm.grad(dm)

    g0 = derivative(d)
    g1 = .5*(derivative(d+change)-derivative(d-change))
    np.testing.assert_allclose(g0, terms['ground_gradient'], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(g0+g1, terms['gradient'], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(terms['potential_gradient']+terms['matrix_gradient'],
                               terms['gradient'], atol=1.e-12, rtol=0.)

    def geometry(x):
        moved = water.set_geom_(x, unit='Bohr', inplace=False)
        cavity = PCM(moved)
        cavity.set(eps=pcm.eps, lebedev_order=11, surface_discretization_method=surface)
        cavity.build()
        v = -cavity._get_v(np.stack([d, change]))
        v[0] += cavity.v_grids_n
        return v, cavity._intermediates['K']

    def energy(v, k):
        return -(1.-1./pcm.eps)*float((.5*v[0]+v[1]) @ np.linalg.solve(k, v[0]))

    xyz = water.atom_coords()
    v0, k0 = geometry(xyz)
    direction = np.zeros_like(xyz)
    direction[0, 1] = 1.
    estimates = []
    for h in (2.e-4, 1.e-4):
        vp, kp = geometry(xyz+h*direction)
        vm, km = geometry(xyz-h*direction)
        estimates.append(np.array([energy(vp, k0)-energy(vm, k0),
                                   energy(v0, kp)-energy(v0, km)])/(2*h))
    extrapolated = (4*estimates[1]-estimates[0])/3
    reference = [terms[key][0, 1] for key in ('potential_gradient', 'matrix_gradient')]
    assert min(abs(x) for x in reference) > 1.e-5
    np.testing.assert_allclose(extrapolated, reference, atol=2.e-8, rtol=0.)


def test_tda_grid_and_root_character(water):
    td = solve(water, 'pbe0', level=0, tda=True)
    r = triplet_grad.analyze(td, block_size=512)
    assert r['tda']
    np.testing.assert_allclose(r['gradient'], tda_hessian.gradient(td), atol=1.e-9, rtol=0.)
    fixed = triplet_grad.kernel(td, grid_response=False)
    assert abs(r['grid_gradient']).max() > 1.e-6
    np.testing.assert_allclose(fixed+r['grid_gradient'], r['gradient'], atol=1.e-9, rtol=0.)
    td = solve(water)
    original = triplet_grad.analyze(td)
    swapped = copy(td)
    swapped.xy, swapped.e = list(td.xy), td.e.copy()
    swapped.xy[0], swapped.xy[1] = td.xy[1], tuple(-a for a in td.xy[0])
    swapped.e[:2] = td.e[1::-1]
    index, overlap = _match(td, 1, swapped)
    assert index == 1 and overlap > .999999
    np.testing.assert_allclose(triplet_grad.kernel(swapped, state=index+1), original['gradient'],
                               atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('tda,singlet', [(False, False), (True, False), (True, True)])
def test_rebuilt_static_dielectric(water, tda, singlet):
    td = solve(water, tda=tda, singlet=singlet, optical=2.18)
    drivers = [] if singlet else [triplet_grad.kernel]
    if tda:
        drivers.extend([tda_hessian.gradient, tda_hessian.kernel])
    valid = solve(water, tda=tda, singlet=singlet, eps=2., optical=2.18)
    for driver in drivers:
        assert abs(driver(td)-driver(valid)).max() > 1.e-4
    td._scf.with_solvent.eps = 2.
    td._scf.with_solvent.build()
    for driver in drivers:
        with pytest.raises(ValueError, match='stale static C-PCM'):
            driver(td)


def test_reference_preservation_and_guards(water, monkeypatch):
    td = solve(water)
    scf, optical = td._scf.with_solvent, td.with_solvent
    ks, ko = scf._intermediates['K'].copy(), optical._intermediates['K'].copy()
    initial = triplet_grad.analyze(td)
    assert td._scf.with_solvent is scf and td.with_solvent is optical
    assert np.array_equal(ks, scf._intermediates['K'])
    assert np.array_equal(ko, optical._intermediates['K'])
    with pytest.raises(NotImplementedError, match='Tamm-Dancoff'):
        tda_hessian.gradient(td)
    with pytest.raises(NotImplementedError, match='triplet'):
        triplet_grad.kernel(solve(water, singlet=True))
    for obj, key, value, error in (
        (td._scf, 'max_memory', 1., MemoryError),
        (td, 'wfnsym', 'A1', NotImplementedError),
        (td, 'frozen', 1, NotImplementedError),
        (td, 'e', np.full_like(td.e, td.e[0]), NotImplementedError),
        (scf, 'eps', 3., ValueError),
        (scf, 'frozen', True, NotImplementedError),
        (optical, 'eps', 3., ValueError),
        (optical, 'method', 'IEF-PCM', NotImplementedError),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, key, value)
            with pytest.raises(error):
                triplet_grad.kernel(td)
    # Rebuilding the same static field is harmless. The optical field
    # can also change independently for a pure triplet transition.
    scf.build()
    optical.eps = 2.18
    optical.build()
    repeated = triplet_grad.analyze(td)
    assert repeated['cpcm']['transition_eps'] == 2.18
    np.testing.assert_allclose(repeated['gradient'], initial['gradient'], atol=1.e-11, rtol=0.)
    x, y = td.xy[0]
    td.xy[0] = x, -y
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        triplet_grad.kernel(td)


def test_orca_controls():
    data = json.loads(ARCHIVE.read_text())
    cases = data['cases']
    assert len(list(inputs())) == 5*len(cases)+32*len(VECTORS)
    assert data['program'] == 'ORCA 7.0.0'
    for name, i, deck in inputs():
        case = cases[name]
        if not i:
            assert case['input'] == deck
        mode = name.split('-')[-1]
        if mode.startswith('vac'):
            assert 'CPCM' not in deck and case['points'] == 0
        else:
            assert f'CPCMEq {mode != "opt"}' in deck
        assert ('TDA true' in deck) == mode.endswith('tda')
        assert abs(case['ground']+case['excitation']-case['energies'][0]) < 1.e-11
        assert abs(case['printed']-case['excitation']) < 6.e-10
    for name in CASES:
        eq, opt = (data['cases'][name+'-'+setting] for setting in ('eq', 'opt'))
        assert eq['points'] == opt['points'] == 238
        assert min(eq['min_gap'], opt['min_gap']) > 1.e-3
        if '-t' in name:
            np.testing.assert_allclose(eq['energies'], opt['energies'], atol=1.e-9, rtol=0.)
            np.testing.assert_allclose(eq['gradient'], opt['gradient'], atol=1.e-8, rtol=0.)
        else:
            assert abs(eq['energies'][0]-opt['energies'][0]) > 1.e-5
    rows = {r['case']: r for r in probes(data)}
    assert len(rows) == 2*len(CASES)+len(CONTROLS)
    for mode in ('roots2', 'eq', 'opt', 'roots6', 'vac'):
        assert rows['hf-t2-'+mode]['error'] > .013
    for name, row in rows.items():
        if name.endswith('tda'):
            assert abs(row['error']) < 2.e-6


def test_orca_cross_root_predictions():
    """Regenerate all signed errors and two independent excitation-index hypotheses."""
    data = json.loads(ARCHIVE.read_text())
    rows = {r['case']: r for r in vectors(data)}
    for name in ('hf-t1-eq', 'hf-s1-eq'):
        assert np.max(np.abs(rows[name]['error'])) < 1.e-8
    t2 = np.array(rows['hf-t2-eq']['gradient'])
    for label in ('s1', 't1', 't3'):
        other = rows[f'hf-{label}-eq']
        for key in ('gradient', 'extrapolated'):
            assert abs(t2-other[key]).max() > .1
    for name in ('hf-t2-eq', 'hf-t2-vac', 'h2s-t2-vac'):
        track = data['cases'][name]['tracking']
        assert track['displaced'] == 36
        assert min(track['min_overlap']) > .999 and max(track['max_other']) < .2
        assert min(track['y_norm']) > .01
    for name in ('hf-t4-roots6', 'hf-t4-vacroots6', 'h2s-t4-vacroots6'):
        case = data['cases'][name]
        assert len(case['sector']) == 6 and case['min_gap'] > .03
    checks = list(predictions(data))
    assert len(checks) == 8
    for row in checks:
        assert row['max_error'] > 1.e-3
        assert row['residual'] < 2.e-6
        if '-t4-' in row['case']:
            assert row['previous_residual'] > 1.e-3
    pbe = list(axis_predictions(data))
    assert len(pbe) == 2
    for row in pbe:
        assert abs(row['error']) > 9.e-3 and abs(row['residual']) < 1.e-5
        if '-t4-' in row['case']:
            assert abs(row['previous_residual']) > 1.e-3
