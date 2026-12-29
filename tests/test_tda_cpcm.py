"""Derivative, dielectric, cavity and state checks for LR-C-PCM TDA."""
from copy import copy

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import libxc

from benchmarks.tda_cpcm import ATOMS, METHODS, overlap, reference
from benchmarks.tda_cpcm_orca import inputs, probes, root_character
from benchmarks.tda_hessian import flat
from benchmarks.triplet_grad import solve
from electrolites import _td_response, tda_hessian


@pytest.fixture(scope='module')
def water():
    return gto.M(atom=ATOMS['water'], basis='sto-3g', verbose=0)


def _solve(mol, method='hf', spin='s', eq=False, surface='ISWIG', **kw):
    return reference(mol, method, spin, eq, surface=surface, order=11, level=0, **kw)


@pytest.fixture(scope='module')
def singlet(water):
    return _solve(water)


@pytest.mark.parametrize('method,spin,eq,surface,state', [
    ('hf', 's', False, 'ISWIG', 1), ('hf', 's', True, 'SWIG', 2),
    ('hf', 't', False, 'SWIG', 1), ('hf', 't', True, 'ISWIG', 1),
    ('lda', 's', False, 'SWIG', 1), ('lda', 't', True, 'ISWIG', 1),
    ('vwn', 't', False, 'SWIG', 1), ('pbe', 's', True, 'ISWIG', 1),
    ('pbe0', 's', False, 'ISWIG', 1), ('pbe0', 't', True, 'SWIG', 1),
    ('cam', 's', True, 'ISWIG', 1), ('cam', 't', False, 'SWIG', 1),
    ('tpssh', 's', False, 'SWIG', 1), ('tpss', 't', True, 'ISWIG', 1),
    ('m11', 's', False, 'ISWIG', 1), ('m11', 't', True, 'SWIG', 1),
    ('cam', 's', False, 'SWIG', 2), ('m11', 't', True, 'ISWIG', 2),
])
def test_reoptimized_derivatives(water, method, spin, eq, surface, state):
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('Libxc without fourth derivatives')

    def build(mol):
        return _solve(mol, method, spin, eq, surface, eps=24.5, optical=2.18)

    td = build(water)
    result = tda_hessian.analyze(td, state, block_size=317)
    assert result['cpcm']['transition_eps'] == (24.5 if eq else 2.18)
    assert result['cpcm']['surface'] == surface
    h = result['hessian']
    np.testing.assert_allclose(h.sum(axis=0), 0., atol=1.e-8)
    for key in ('root_residual', 'orbital_residual', 'cpscf_residual', 'cptda_residual', 'asymmetry'):
        assert result[key] < 1.e-8
    d = np.random.default_rng(418).normal(size=(3, 3))
    d /= np.linalg.norm(d)
    estimates = []
    for step in (.001, .0005):
        e, g = [], []
        for sign in (1, -1):
            xyz = water.atom_coords()+sign*step*d
            moved = build(water.set_geom_(xyz, unit='Bohr', inplace=False))
            assert overlap(td, moved, state) > .99
            e.append(moved._scf.e_tot + moved.e[state-1]-result['energy'])
            g.append(tda_hessian.gradient(moved, state))
        estimates.append(((e[0]-e[1])/(2*step), sum(e)/step**2, (g[0]-g[1])/(2*step)))
    first, second, derivative = [(4*b-a)/3 for a, b in zip(*estimates)]
    hv = flat(h) @ d.ravel()
    assert abs(first-(result['gradient']*d).sum()) < 2e-8
    assert abs(second-hv @ d.ravel()) < 5e-6
    np.testing.assert_allclose(derivative.ravel(), hv, atol=2.e-8, rtol=0.)


@pytest.mark.parametrize('spin', ['s', 't'])
def test_dielectric_limits(water, spin):
    # Removing both dielectric factors recovers the vacuum result.
    vacuum = solve(water, 'rhf', True, dense=True, polish=True, singlet=spin == 's')
    a = tda_hessian.analyze(vacuum)
    b = tda_hessian.analyze(_solve(water, spin=spin, eps=1., optical=1.))
    assert b['cpcm']['coupling'] == b['cpcm']['ground_energy'] == 0.
    for key in ('energy', 'gradient', 'hessian'):
        np.testing.assert_allclose(a[key], b[key], atol=1.e-9, rtol=0.)
    eq = tda_hessian.analyze(_solve(water, spin=spin, eq=True))
    fast = tda_hessian.analyze(_solve(water, spin=spin))
    same = tda_hessian.analyze(_solve(water, spin=spin, optical=80.151))
    for key in ('energy', 'gradient', 'hessian'):
        np.testing.assert_allclose(eq[key], same[key], atol=1.e-11, rtol=0.)
        difference = np.max(abs(eq[key]-fast[key]))
        if spin == 's':
            assert difference > 1.e-5
        else:
            assert difference < 1.e-11
    if spin == 't':
        assert eq['cpcm']['coupling'] == 0.
        assert np.max(abs(eq['hessian']-a['hessian'])) > 1.e-3


def test_unmodified_scf_and_transition_field(singlet):
    td = singlet
    mf = td._scf
    ground, optical = mf.with_solvent, td.with_solvent
    field = ground.v.copy()
    q = ground._intermediates['q'].copy()
    env = td.mol._env.copy()
    g = tda_hessian.gradient(td)
    r = tda_hessian.analyze(td)
    np.testing.assert_allclose(g, r['gradient'], atol=1.e-12)
    assert r['cpcm']['ground_energy'] == pytest.approx(ground.e, abs=1.e-11)
    # Compare with the change of the full PySCF TDA action at fixed orbitals.
    x = np.sqrt(2.)*td.xy[0][0].reshape(1, -1)
    delta = td.gen_vind()[0](x)-td.undo_solvent().gen_vind()[0](x)
    assert r['cpcm']['coupling'] == pytest.approx(float((delta*x).sum()), abs=1.e-12)
    assert r['cpcm']['coupling'] < 0.
    assert td.with_solvent is optical and mf.with_solvent is ground
    assert not ground.equilibrium_solvation and not td.equilibrium_solvation
    np.testing.assert_array_equal(ground.v, field)
    np.testing.assert_array_equal(ground._intermediates['q'], q)
    np.testing.assert_array_equal(td.mol._env, env)
    # Other consumers of the vacuum response still reject solvent.
    with pytest.raises(NotImplementedError):
        _td_response.solve(td, 1)


def test_pyscf_iterative_default(water):
    mf = scf.RHF(water).PCM()
    mf.with_solvent.lebedev_order = 11
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    td = mf.TDA().set(nstates=3, conv_tol=1.e-9, lindep=1.e-16).run()
    result = tda_hessian.analyze(td)
    assert result['cpcm']['transition_eps'] == td.with_solvent.eps
    target = _solve(water, surface='SWIG', eps=mf.with_solvent.eps, optical=td.with_solvent.eps)
    np.testing.assert_allclose(result['hessian'], tda_hessian.kernel(target), atol=2.e-8, rtol=0.)


def test_gradient_without_lxc(water, monkeypatch):
    td = _solve(water, 'pbe')
    monkeypatch.setattr(libxc, 'test_deriv_order', lambda xc, n, **kw: n < 4)
    assert np.isfinite(tda_hessian.gradient(td)).all()
    with pytest.raises(NotImplementedError, match='fourth'):
        tda_hessian.kernel(td)


@pytest.mark.parametrize('attr,value', [('method', 'IEF-PCM'), ('method', 'COSMO'), ('frozen', True)])
@pytest.mark.parametrize('channel', ['scf', 'td'])
def test_unsupported_models(singlet, attr, value, channel, monkeypatch):
    obj = (singlet if channel == 'td' else singlet._scf).with_solvent
    monkeypatch.setattr(obj, attr, value)
    with pytest.raises(NotImplementedError, match='unfrozen C-PCM'):
        tda_hessian.kernel(singlet)


def test_mismatched_cavities(singlet):
    td = copy(singlet)
    td.with_solvent = copy(singlet.with_solvent)
    td.with_solvent.lebedev_order = 17
    td.with_solvent.build()
    with pytest.raises(NotImplementedError, match='same C-PCM cavity'):
        tda_hessian.kernel(td)


def test_stale_dielectric_and_budget(singlet, monkeypatch):
    with pytest.raises(MemoryError, match='max_memory'):
        tda_hessian.kernel(singlet, max_memory=1.)
    monkeypatch.setattr(singlet.with_solvent, 'eps', 3.)
    with pytest.raises(ValueError, match='stale'):
        tda_hessian.kernel(singlet)


def test_orca_internal_derivatives():
    decks = dict(inputs())
    assert len(decks) == 156
    assert all('CPCMEq' in deck and deck.endswith('*\n') for deck in decks.values())
    data = list(probes())
    assert len(data) == 53
    for row in data:
        if row['step'] != .002:
            continue
        assert abs(row['energy_fd']-row['gradient_fd']) < 4.e-5
        if row['case'].startswith('hf-s'):
            assert abs(row['analytic']-row['gradient_fd']) > .08
            if 'numerical' in row:
                assert abs(row['numerical']-row['gradient_fd']) < 1.e-6
        if row['surface'] == 'fixed':
            assert row['points'] == [238]*3


def test_orca_triplet_numbering():
    deck = dict(inputs())['fixed/hf-t1-True-0']
    text = 'Program Version 7.0.0\n'
    for i in range(1, 9):
        text += f'STATE  {i}:  E=   0.{i} au   Mult {1 if i <= 4 else 3}\n'
        text += f'    4a ->   {i}a  :     0.95 (c= 0.97468)\n'
    with pytest.raises(ValueError, match='completed'):
        root_character(deck, text)
    r = root_character(deck, text+'ORCA TERMINATED NORMALLY\n')
    assert r == dict(root='T1', energy=.5, gap=.1, occ='4a', vir='5a', weight=.95)
