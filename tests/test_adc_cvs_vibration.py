"""Core orbital transport, electronic gauges and complete CVS surfaces."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import lib, scf

from benchmarks import adc_cvs_vibration as checks, adc_vibration as avchecks
from benchmarks import radc_grad, uadc_grad
from electrolites import adc_cvs_vibration as cv
from electrolites import adc_vibration as av, vibronic


@pytest.mark.parametrize('name,fit,jk,corr,both', [
    ('water', False, False, False, False),
    ('radical', True, False, False, False),
    ('triplet', False, False, False, False),
    ('selected', False, True, False, True),
    ('unequal', True, False, True, True),
    ('offset', False, True, False, False)])
def test_determinant_force_and_field(name, fit, jk, corr, both):
    row = checks.check(name, fit, jk, corr=corr, both=both)
    assert row['overlap'] > .999
    if name == 'triplet':
        assert row['strength'] < 1.e-15


@pytest.mark.parametrize('name', ('water', 'radical'))
def test_mp2_reference_choice(name):
    mol = radc_grad.water() if name == 'water' else uadc_grad.radical()
    points = []
    for ref in ('solver', 'all-active'):
        s = checks.scanner(mol, name, reference=ref)
        s(mol)
        points.append(s.result)
    a, b = points
    assert a.response.reference_energy-b.response.reference_energy > 1.e-6
    assert_allclose(a.response.relative_gradient, b.response.relative_gradient, atol=1.e-9)
    assert_allclose(a.response.relative_dipole, b.response.relative_dipole, atol=1.e-9)
    assert_allclose(a.strength_tensor, b.strength_tensor, atol=1.e-10)


@pytest.mark.parametrize('name', ['selected', 'offset'])
def test_canonical_permutation_and_phase(name, monkeypatch):
    uhf = name == 'offset'
    mol = uadc_grad.radical() if uhf else radc_grad.water()
    s = checks.scanner(mol, name)
    s(mol)
    center = s.result
    previous = av._reference

    def reordered(*args):
        mf = previous(*args)
        for spin in range(2 if uhf else 1):
            order = np.arange(mol.nao)
            order[0], order[2] = 2, 0
            if uhf and spin:
                order[0], order[1] = 1, 2
            order[-1], order[-2] = order[-2], order[-1]
            signs = np.random.default_rng(150+spin).choice([1., -1.], size=mol.nao)
            c = mf.mo_coeff[spin] if uhf else mf.mo_coeff
            e = mf.mo_energy[spin] if uhf else mf.mo_energy
            c[:] = c[:, order]*signs
            e[:] = e[order]
        return mf

    monkeypatch.setattr(av, '_reference', reordered)
    s(mol)
    p = s.result
    assert p.core_orbitals == (((1, 3), (0,)) if uhf else (0,))
    assert p.frozen == (((2, 5), (2, 5, 6)) if uhf else (2, 3))
    assert p.orbital_overlap > .999999 and p.overlap > .999999
    for attr in ('gradient', 'energy', 'transition_dipole', 'strength_tensor'):
        assert_allclose(getattr(p, attr), getattr(center, attr), atol=1.e-8, rtol=0.)
    # Labels of the accepted point are used on the next step, while
    # the original scanner configuration stays fixed.
    monkeypatch.setattr(av, '_reference', previous)
    s(mol)
    assert s.result.core_orbitals == center.core_orbitals == s.core_orbitals
    assert s.result.frozen == center.frozen == s.frozen


def test_complete_orbital_group_and_ambiguous_boundary():
    mf = radc_grad.reference(radc_grad.water())[0]
    trial = mf.copy()
    trial.mo_coeff = mf.mo_coeff.copy()
    trial.mo_coeff[:, :2] = mf.mo_coeff[:, :2] @ np.array([[1., 1.], [-1., 1.]])/np.sqrt(2.)
    trial.mo_energy = mf.mo_energy.copy()
    trial.mo_energy[:2] = trial.mo_energy[0]
    core, frozen, score = cv._transport(mf, trial, (0, 1), (3,), False)
    assert (core, frozen) == ((0, 1), (3,)) and score > .999999
    with pytest.raises(RuntimeError, match='ambiguous'):
        cv._transport(mf, trial, (0,), (), False)
    with pytest.raises(ValueError, match='degenerate orbital'):
        cv._transport(trial, trial, (0,), (), False)
    with pytest.raises(ValueError, match='degenerate orbital'):
        cv._transport(trial, mf, (0,), (), False)


def _change_frame(adc, block, rotation):
    """Change eigenvector phases or the basis of a degenerate eigenspace."""
    es = adc._adc_es
    es.U[:, block] = es.U[:, block] @ rotation
    adc.U[:, block] = es.U[:, block]
    parts = es.X if isinstance(es.X, (tuple, list)) else (es.X,)
    for x in parts:
        y = x[block]
        x[block] = (rotation.T @ y.reshape(len(y), -1)).reshape(y.shape)


@pytest.mark.parametrize('name', ['water', 'radical'])
def test_unequal_signs_on_one_side(name, monkeypatch):
    mol = radc_grad.water() if name == 'water' else uadc_grad.radical()
    s = checks.scanner(mol, name)
    motion = np.zeros((3, 3))
    motion[2, 2] = 1.
    ref = s.directional(motion, order=4)
    baseline = cv.Scanner._window

    def changed(self, mf, *args):
        adc = baseline(self, mf, *args)
        if mf.mol.atom_coords()[2, 2] > mol.atom_coords()[2, 2]:
            _change_frame(adc, [0], -np.eye(1))
        return adc

    monkeypatch.setattr(cv.Scanner, '_window', changed)
    test = s.directional(motion, order=4)
    for before, after in zip(ref['samples'], test['samples'], strict=True):
        assert before.phase == (-after.phase if after.displacement > 0 else after.phase)
    for field in ('gradient_derivative', 'transition_derivative', 'strength_derivative'):
        assert_allclose(ref[field], test[field], atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('atom,name,first', [('Li', 'water', 1), ('B', 'radical', 0)])
def test_independent_pi_rotations(atom, name, first, monkeypatch):
    mol = avchecks.diatomic(atom, 1.5 if atom == 'Li' else 1.25)
    s = checks.scanner(mol, name, index=first, nstates=2, nroots=4)
    motion = np.zeros((2, 3))
    motion[1, 2] = 1.
    ref = s.directional(motion)
    center = s.result
    assert center.phase is None and center.index is None and center.indices == (first, first+1)
    baseline = cv.Scanner._window
    rng = np.random.default_rng(914)

    def rotated(self, mf, *args):
        adc = baseline(self, mf, *args)
        q = np.linalg.qr(rng.normal(size=(2, 2)))[0]
        _change_frame(adc, list(center.indices), q)
        return adc

    monkeypatch.setattr(cv.Scanner, '_window', rotated)
    test = s.directional(motion)
    assert s.result is center
    for field in ('gradient_derivative', 'transition_derivative', 'strength_derivative'):
        assert_allclose(ref[field], test[field], atol=2.e-9, rtol=0.)
    for p in test['samples']:
        assert p.phase is None and p.indices == center.indices
        assert_allclose(p.rotation @ p.rotation.T, np.eye(2), atol=1.e-13)


def test_pi_pair_splits_and_recombines():
    mol = checks.linear()
    with pytest.raises(ValueError, match='degenerate roots'):
        checks.scanner(mol, 'nitrogen')(mol)
    s = checks.scanner(mol, 'nitrogen', nstates=2, nroots=4)
    s(mol)
    center = s.result
    coords = mol.atom_coords()
    coords[2, 0] += .05
    moved = mol.set_geom_(coords, unit='Bohr', inplace=False)
    s(moved)
    split = s.result
    assert split.overlap > .999 and np.ptp(split.energies[:2]) > 1.e-4
    states = []
    for index in (0, 1):
        trial = checks.scanner(moved, 'nitrogen', index=index)
        trial(moved)
        states.append(trial.result)
    for attr in ('gradient', 'dipole', 'dm1'):
        mean = np.mean([getattr(q.response, attr) for q in states], axis=0)
        assert_allclose(getattr(split.response, attr), mean, atol=1.e-9)
    assert_allclose(split.strength_tensor, sum(q.strength_tensor for q in states), atol=1.e-10)
    s(mol)
    assert s.result.overlap > .999
    assert_allclose(s.result.transition_dipole, center.transition_dipole, atol=1.e-9)


def test_model_guard_and_transaction(monkeypatch):
    mol = radc_grad.water()
    s = checks.scanner(mol, 'water')
    assert isinstance(s, lib.GradScanner)
    s(mol)
    saved = s.result
    original = cv.Scanner._window

    def incomplete(self, *args):
        adc = original(self, *args)
        adc.rank_check['complete'] = False
        return adc

    monkeypatch.setattr(cv.Scanner, '_window', incomplete)
    motion = np.ones((3, 3))
    with pytest.raises(RuntimeError, match='incomplete CVS'):
        s.directional(motion)
    assert s.converged and s.result is saved
    with pytest.raises(RuntimeError, match='incomplete CVS'):
        s(mol)
    assert not s.converged and s.result is saved
    with pytest.raises(RuntimeError, match='retry'):
        s.directional(motion)
    monkeypatch.setattr(cv.Scanner, '_window', original)
    s(mol)
    assert s.result.overlap > .99999 and s.converged
    for attr, value in [('frozen', (1,)), ('core_orbitals', (1,)), ('include_double_core', True),
                        ('triplet', True), ('reference', 'all-active'), ('verify_count', False)]:
        trial = copy(s)
        setattr(trial, attr, value)
        with pytest.raises(ValueError, match='electronic model'):
            trial(mol)


@pytest.mark.parametrize('opts', [
    {}, dict(ncvs=1, core_orbitals=[0]), dict(ncvs=True), dict(ncvs=0), dict(ncvs=6),
    dict(core_orbitals=(0, 0)), dict(core_orbitals=(0,), frozen=1),
    dict(ncvs=1, nstates=2, nroots=2), dict(ncvs=1, nstates=False),
    dict(ncvs=1, correlate_core=1), dict(ncvs=1, reference='bad')])
def test_invalid_inputs(opts):
    with pytest.raises(ValueError):
        cv.Scanner(scf.RHF(radc_grad.water()), backend='cpu', **opts)


def test_invalid_uhf_selections():
    mf = scf.UHF(uadc_grad.radical())
    with pytest.raises(ValueError, match='two UHF'):
        cv.Scanner(mf, backend='cpu', core_orbitals=(0,))
    with pytest.raises(ValueError, match='triplet projection'):
        cv.Scanner(mf, backend='cpu', ncvs=1, triplet=True)


@pytest.mark.parametrize('nstates,index', [(1, 4), (2, 2)])
def test_physical_crossing_in_ion_and_stencil_abort(nstates, index):
    from pyscf import gto

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.17', charge=1, spin=1, basis='sto-3g', verbose=0)
    s = checks.scanner(mol, 'radical', index=index, nstates=nstates, nroots=6)
    s(mol)
    initial = s.result
    motion = np.zeros((2, 3))
    motion[1, 2] = 1.
    with pytest.raises(RuntimeError, match='crossing in the stencil'):
        s.directional(motion, step=.02)
    assert s.result is initial
    s(mol.set_geom_('Li 0 0 0; H 0 0 1.18', unit='Angstrom', inplace=False))
    assert s.result.overlap > .9999
    if nstates == 1:
        assert initial.indices == (4,) and s.result.indices == (2,)
        assert s.result.strength_tensor[2, 2] > .04
    else:
        assert initial.indices == (2, 3) and s.result.indices == (3, 4)
        assert abs(s.result.strength_tensor[2, 2]) < 1.e-15
    s(mol)
    assert s.result.indices == initial.indices


def test_rotation_of_initial_frame_at_split_pair(monkeypatch):
    mol = checks.linear()
    direction = np.zeros((3, 3))
    direction[2] = [1., 0., .2]
    original = cv.Scanner._window
    q = np.array([[.8, .6], [.6, -.8]])

    def rotated(self, *args):
        adc = original(self, *args)
        if self.result is None:
            _change_frame(adc, [0, 1], q)
        return adc

    def evaluate():
        s = checks.scanner(mol, 'carbon', nstates=2, nroots=4)
        return s.directional(direction, step=.01)

    first = evaluate()
    monkeypatch.setattr(cv.Scanner, '_window', rotated)
    second = evaluate()
    assert_allclose(q.T @ first['transition_derivative'], second['transition_derivative'],
                    atol=1.e-9, rtol=0.)
    assert_allclose(first['strength_derivative'], second['strength_derivative'], atol=1.e-10)
    assert_allclose(first['gradient_derivative'], second['gradient_derivative'], atol=1.e-10)


@pytest.mark.parametrize('uhf', (False, True))
def test_zero_correlation_df_reference(uhf):
    from electrolites.cc_family_grad import _separable_gradient

    mf = (uadc_grad.reference(uadc_grad.radical(), jk=True)[0] if uhf else
          radc_grad.reference(radc_grad.water(), jk=True)[0])
    grad = mf.nuc_grad_method()
    p, w = mf.make_rdm1(), grad.make_rdm1e()
    if uhf:
        w = w.sum(axis=0)
    else:
        p = np.stack((.5*p, .5*p))
    actual = _separable_gradient(mf, mf, p, np.zeros_like(p), w)
    assert_allclose(actual, grad.kernel(), atol=2.e-9, rtol=0.)


def test_core_stationary_surface_and_isotopes():
    mol = avchecks.diatomic('Li', 1.50008015088)
    s = checks.scanner(mol, 'water', index=1, nstates=2, nroots=4)
    derivatives = s.hessian()
    assert len(derivatives.samples) == 12 and s.result.indices == (1, 2)
    assert derivatives.transition_derivative.shape == (2, 3, 2, 3)
    assert derivatives.strength_derivative.shape == (2, 3, 3, 3)
    assert checks._covariance(derivatives) < 2.e-6
    light, heavy = checks._isotopes(derivatives)
    assert light[0] > heavy[0] > 0. and light[1] > heavy[1] > 0.
    with pytest.raises(ValueError, match='isolated state'):
        derivatives.vibronic(grid=[1., 2.])


def test_isolated_band_uses_core_gradient_and_transition_derivative():
    s = checks.scanner(avchecks.diatomic('Li', 1.52), 'water', nroots=4)
    avchecks._bond(s, 'Li', True)
    ground = s.hessian()
    s(avchecks.diatomic('Li', 1.5052902321))
    excited = s.hessian()
    p, q = ground.point, excited.point
    settings = dict(grid=np.linspace(430000., 475000., 301), temperature=0., gamma=250.)
    ref = vibronic.adiabatic_hessians(
        p.mol, ground.reference_hessian, q.mol, excited.hessian,
        q.energy-p.response.reference_energy, p.transition_dipole,
        dipole_derivative=ground.ir(reference=True)['transition_derivative'], **settings)
    band = ground.vibronic(excited, **settings)
    assert_allclose(band['absorption'], ref['absorption'], rtol=1.e-10, atol=1.e-10)
    assert np.linalg.norm(band['absorption_ht']) > 0.
    fc = ground.vibronic(excited, ht=False, **settings)
    assert_allclose(band['absorption_fc'], fc['absorption'], rtol=1.e-10, atol=1.e-9)
    # Compare the physical bond-coordinate integral with the
    # time-dependent oscillator trace, including isotope substitution.
    for m, t, ht in ((1.007825032, 0., False), (2.014101778, 600., True)):
        checks.band(ground, excited, isotope=m, temperature=t, ht=ht)


@pytest.mark.parametrize('solver', ['auto', 'lanczos', 'rootwise'])
def test_buffer_is_counted_and_expanded(solver):
    mol = avchecks.diatomic('Li', 1.5)
    s = cv.Scanner(scf.RHF(mol), backend='cpu', ncvs=1, solver=solver)
    s(mol)
    p = s.result
    assert p.window_sizes == (2, 3) and p.groups == ((0,), (1, 2))
    assert p.next_energy > p.energies[-1] and p.indices == (0,)
    d = s.directional(np.array([[0., 0., 0.], [0., 0., 1.]]))
    assert all(sample.window_sizes == (2, 3) for sample in d['samples'])
