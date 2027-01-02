"""Matched spin windows, core projection, gradients and independent SOC controls."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import scf
from scipy.spatial.transform import Rotation

from benchmarks.adc_cvs_soc import P_SHELL, angular, reference, shell, solve
from benchmarks.adc_soc import _fit, explicit
from benchmarks.radc_cvs import independent
from electrolites import (adc_ee, adc_ic, adc_ops, adc_population, adc_rixs, adc_soc, adc_tracking,
                          adc_vibration, radc_count, radc_grad, uadc_tracking)


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.fixture(scope='module')
def argon():
    return reference(basis='6-31g', atom='Ar 0 0 0')


@pytest.mark.parametrize('frozen,core,corr,both,fit', [
    ((), (0,), False, False, False),
    ((0, 6), (1, 3), False, True, True),
    ((0, 3), (1,), True, False, False),  # ambiguous packed virtual pair axis
    ((), (0, 2), True, True, True),
])
def test_all_spin_blocks(water, frozen, core, corr, both, fit):
    proj = dict(core_orbitals=core, correlate_core=corr, include_double_core=both)
    s, t, data = solve(water, 2, False, frozen, fit, **proj)
    for adc in (s, t):
        assert adc.rank_check['complete'] and adc.rank_check['counts']['cvs']
        assert adc.rank_check['counts']['backend'] == 'cpu'
        assert adc.correlate_core == corr and adc.include_double_core == both
        assert adc.next_energy > adc.E[-1]
        assert_allclose(adc_ops.analyze(adc, multipoles=False)['f_length'], adc.P, atol=1.e-11)
    assert data.metadata['core_orbitals'] == core
    assert s._adc_es.t2[1] is not None
    assert s.U.shape == (s._space.full, 2)
    assert np.max(abs(s.U[np.setdiff1d(np.arange(len(s.U)), s.configuration_indices)])) == 0.
    assert_allclose(s.e_corr, t.e_corr, atol=1.e-12)
    if not corr:
        for a in s.t2:
            assert_allclose(np.asarray(a)[s._holes], 0., atol=1.e-14)
            assert_allclose(np.asarray(a)[:, s._holes], 0., atol=1.e-14)
        assert_allclose(s.t1[0][s._holes], 0., atol=1.e-14)
    result = explicit(water, data, frozen, fit, **proj)
    assert result['density'] < 1.e-9
    assert result['average']['soc'] < 1.e-12
    assert result['scf']['strength'] < 1.e-10


@pytest.mark.parametrize('fit,corr,both', [
    (False, False, False), (True, False, True), (True, True, False), (False, True, True),
])
def test_complete_singlet_spectrum(water, fit, corr, both):
    # One virtual orbital leaves both same-hole double excitations and
    # distinct-hole pairs in a space small enough to exhaust independently.
    opts = dict(frozen=(0, 6), correlate_core=corr, include_double_core=both)
    core = (1, 3)
    expected = independent(water, 'ee', core, eri=_fit(water.mol, fit), **opts)
    n = len(expected.energy)
    assert n == (9 if both else 6)
    s = adc_ee.solve(water, n, core_orbitals=core, auxbasis='cc-pvdz-ri' if fit else None,
                     **opts)
    assert s.dimension == n and np.isposinf(s.next_energy)
    assert s.rank_check['observed'][-1, 1] == n
    assert_allclose(s.E, expected.energy, atol=1.e-10, rtol=0.)
    assert_allclose(s.P, expected.strength, atol=1.e-10, rtol=0.)
    assert_allclose(s.e_corr, expected.mp2, atol=1.e-12, rtol=0.)
    assert_allclose(s.single_weights().sum(axis=1), np.ones(2), atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='nroots'):
        adc_ee.solve(water, n+1, core_orbitals=core, **opts)


def test_fitted_hf_explicit_conventional_moments(water):
    mf = scf.RHF(water.mol).density_fit().run(conv_tol=1.e-13)
    s, t, data = solve(mf, 2, False, (0, 6), False, core_orbitals=(1, 3))
    assert s.with_df is t.with_df is None
    assert not data.metadata['fitted']
    assert explicit(mf, data, (0, 6), False, core_orbitals=(1, 3))['density'] < 1.e-9
    prior = s.E.copy()
    s.kernel(nroots=1)
    assert s.with_df is None and s.rank_check is None
    assert_allclose(s.E, prior[:1], atol=1.e-10, rtol=0.)
    assert_allclose(s.next_energy, prior[1], atol=1.e-10, rtol=0.)


def test_full_projection_limit(water):
    base = adc_soc.run(water, 3, somf_device='cpu')
    result = adc_soc.run(water, 3, ncvs=5, correlate_core=True, include_double_core=True,
                         somf_device='cpu')
    assert result.metadata['core_orbitals'] == tuple(range(5))
    assert result.metadata['verified_count']
    assert_allclose(result.socc_cm, base.socc_cm, atol=1.e-8)
    assert_allclose(result.energies, base.energies, rtol=0., atol=1.e-10)
    assert_allclose(result.grouped()['f_length'], base.grouped()['f_length'], atol=1.e-10)


def test_labels_and_signed_transition_phase(water):
    s, t, _ = solve(water, 2, False, (), False, core_orbitals=(0,))
    reference = adc_soc.mix(s, t, somf_device='cpu')
    other = copy(water)
    other.mo_coeff = water.mo_coeff.copy()
    other.mo_coeff[:, [0, 2, -1]] *= -1.
    changed = adc_ee.solve(other, 2, ncvs=1, triplet=True)
    result = adc_soc.mix(s, changed, somf_device='cpu')
    assert_allclose(result.socc_cm, reference.socc_cm, atol=1.e-8)
    assert_allclose(result.grouped()['f_length'], reference.grouped()['f_length'], atol=1.e-11)
    bad = copy(changed)
    bad._adc_es = copy(changed._adc_es)
    bad._adc_es.X = tuple(-x for x in changed._adc_es.X)
    with pytest.raises(ValueError, match='signed'):
        adc_soc.densities(s, bad)


def test_exact_projected_roots_still_need_the_rank_check(water):
    s, t, _ = solve(water, 2, False, (), False, ncvs=1)
    es = copy(s._adc_es)
    a, _ = es.gen_matvec(eris=es.transform_integrals())
    error = a(es.U[:, 1].copy())-es.E[1]*es.U[:, 1]
    assert np.linalg.norm(error) > 1.e-4
    assert np.linalg.norm(s._space.reduce(error)) < 1.e-9
    # Drop an entire low root. The remaining column is still exact.
    s._adc_es = es
    for name in ('E', 'P', 'X', 'conv', 'residual'):
        setattr(es, name, getattr(es, name)[1:])
    es.U = es.U[:, 1:]
    assert not radc_count.audit(s)['complete']
    with pytest.raises(ValueError, match='incomplete ADC spectrum'):
        adc_soc.densities(s, t)


def test_minimal_space():
    mf = reference('hydrogen')
    s, t, data = solve(mf, 1, False, (), True, ncvs=1)
    assert s.dimension == t.triplet_dimension == 1
    assert np.isinf(s.next_energy) and np.isinf(t.next_energy)
    assert s.e_corr == t.e_corr == 0.
    assert_allclose(data.mix(somf_device='cpu').soc, 0., atol=1.e-12)
    assert_allclose(data.reference, mf.make_rdm1(), atol=1.e-12)
    # The repeated occupied and virtual labels support one further singlet
    # double, while the odd spin space is still one-dimensional.
    result = adc_soc.run(mf, 2, triplet_roots=1, ncvs=1, include_double_core=True,
                         somf_device='cpu')
    assert (result.metadata['nsinglets'], result.metadata['ntriplets']) == (2, 1)
    assert result.soc.shape == (6, 6)
    assert_allclose(result.soc, 0., atol=1.e-12)


@pytest.mark.parametrize('triplet', [False, True])
def test_cvs_boundaries(argon, triplet):
    opts = dict(core_orbitals=P_SHELL, triplet=triplet, frozen=2)
    with pytest.raises(RuntimeError, match='spectral ranks'):
        adc_ee.solve(argon, 1, max_roots=2, **opts)
    with pytest.warns(RuntimeWarning, match='degenerate'):
        partial = adc_ee.solve(argon, 1, verify_count=False, **opts)
    assert partial.truncated_multiplet
    with pytest.raises(ValueError, match='incomplete'):
        adc_ops.analyze(partial)
    complete = adc_ee.solve(argon, 1, **opts)
    assert complete.window_sizes == (1, 3)
    groups = adc_ops.analyze(complete, group_degenerate=True)
    assert_allclose(groups['f_length'], [complete.P.sum()], atol=1.e-11)
    assert not complete.truncated_multiplet
    partner = adc_ee.solve(argon, 3, **dict(opts, triplet=not triplet))
    pair = (partner, partial) if triplet else (partial, partner)
    with pytest.raises(ValueError, match='incomplete'):
        adc_soc.densities(*pair, verify_count=False)
    if not triplet:
        with pytest.raises(ValueError, match='centroid'):
            radc_grad.kernel(complete, gradient=False)
        with pytest.raises(ValueError, match='buffer'):
            radc_grad.kernel(complete, gradient=False, group_degenerate=True)
        partial.kernel(nroots=3)
        assert not partial.truncated_multiplet
        assert partial.rank_check is None and partial.window_sizes == (3,)
        assert partial.single_weights().shape == (3, 3)
        assert_allclose(partial.E, complete.E, atol=1.e-10, rtol=0.)


def _turn(adc, q):
    result = copy(adc)
    es = result._adc_es = copy(adc._adc_es)
    result.U = es.U = es.U @ q
    es.X = (tuple(np.einsum('in,ipq->npq', q, x) for x in es.X)
            if isinstance(es.X, (tuple, list)) else np.einsum('in,ipq->npq', q, es.X))
    result.X = es.X
    return result


def test_angular_and_spatial_rotations(argon):
    frozen = shell(argon)
    s, t, data = solve(argon, 1, False, frozen, False, core_orbitals=P_SHELL)
    for one in (False, True):
        check = angular(argon, data, one_electron=one)
        assert check['energy'] < 1.e-10
        assert check['tensor'] < 1.e-10
    q = Rotation.from_rotvec([.2, -.7, .1]).as_matrix()
    r = Rotation.from_rotvec([.65, .3, -.4]).as_matrix()
    other = adc_soc.densities(_turn(s, q), _turn(t, -r))
    ref = data.mix(somf_device='cpu').grouped()
    rotated = other.mix(somf_device='cpu').grouped()
    assert sorted(map(len, ref['groups'])) == [1, 3, 3, 5]
    for key in ('energy', 'f_ss', 'f_tt', 'f_interference', 'f_length', 'f_length_tensor'):
        assert_allclose(rotated[key], ref[key], atol=1.e-10, rtol=0.)
    # Recompute both sectors after rotating the canonical p shell itself.
    mf = copy(argon)
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[:, P_SHELL] = mf.mo_coeff[:, P_SHELL] @ q
    alt = adc_soc.run(mf, 1, frozen=frozen, core_orbitals=P_SHELL, somf_device='cpu')
    assert_allclose(alt.grouped()['f_length_tensor'], ref['f_length_tensor'], atol=1.e-10)


@pytest.mark.parametrize('fit', [False, True])
def test_mixed_conventions(water, fit):
    s, t, _ = solve(water, 2, False, (), fit, ncvs=1)
    common = dict(auxbasis='cc-pvdz-ri' if fit else None)
    with pytest.raises(ValueError, match='CVS and valence'):
        adc_soc.mix(s, adc_ee.solve(water, 2, triplet=True, **common))
    with pytest.raises(ValueError, match='CVS and valence'):
        adc_soc.mix(adc_ee.solve(water, 2, **common), t)
    for opts in (dict(core_orbitals=(1,)), dict(ncvs=1, correlate_core=True),
                 dict(ncvs=1, include_double_core=True)):
        with pytest.raises(ValueError, match='same CVS'):
            adc_soc.mix(s, adc_ee.solve(water, 2, triplet=True, **opts, **common), verify_count=False)


def test_incomplete_shell(argon):
    with pytest.raises(ValueError, match='degenerate occupied'):
        adc_soc.run(argon, 1, core_orbitals=(2,), frozen=2)


@pytest.mark.parametrize('opts', [
    dict(ncvs=0), dict(ncvs=True), dict(core_orbitals=()), dict(core_orbitals=(2, 2)),
    dict(ncvs=1, core_orbitals=(0,)), dict(core_orbitals=(5,)), dict(ncvs=1, frozen=1),
    dict(correlate_core=True), dict(include_double_core=True),
    dict(ncvs=1, include_double_core=1), dict(ncvs=1, correlate_core='yes'),
])
def test_core_selection(water, opts):
    with pytest.raises((TypeError, ValueError)):
        adc_ee.solve(water, 1, **opts)


def test_consumer_guards_and_residual(water):
    with pytest.raises(ValueError, match='alpha and beta'):
        adc_ee.solve(water.to_uhf(), 1, core_orbitals=(0,))
    s, t, data = solve(water, 2, False, (), False, ncvs=1)
    for adc in (s, t):
        with pytest.raises(NotImplementedError, match='valence'):
            adc_ic.blocks(adc, (0,))
        with pytest.raises(NotImplementedError, match='RHF or UHF'):
            adc_vibration.Scanner(adc)
    with pytest.raises(ValueError, match='valence'):
        adc_ops.core_states(s, (0,))
    assert_allclose(adc_population.solve(s)[0].ground.sum(axis=0), data.reference, atol=1.e-11)
    assert radc_count.audit(s)['complete']
    with pytest.raises(ValueError, match='outside'):
        bad = copy(s)
        bad._adc_es = copy(s._adc_es)
        bad._adc_es.U = s.U.copy()
        bad._adc_es.U[s._nvir, 0] = .01
        adc_soc.densities(bad, t, verify_count=False)
    for adc in (s, t):
        old = adc._adc_es.E
        adc._adc_es.E = old.copy()
        adc._adc_es.E[0] += 1.e-4
        with pytest.raises(RuntimeError, match='residual'):
            adc_soc.densities(s, t, verify_count=False)
        adc._adc_es.E = old


@pytest.mark.parametrize('fit', [False, True])
def test_matched_valence_and_rixs(water, fit):
    common = dict(auxbasis='cc-pvdz-ri' if fit else None)
    valence = adc_ee.solve(water, 3, frozen=1, **common)
    core = adc_ee.solve(water, 2, ncvs=1, **common)
    projected = adc_ops.core_states(valence, (0,), 2)
    x = adc_ops.core_valence(valence, core, 'all')
    y = adc_ops.core_valence(valence, projected, 'all')
    for key in ('energy', 'f_length', 'f_velocity'):
        assert_allclose(x[key], y[key], atol=1.e-10, rtol=0.)
    lines = adc_rixs.analyze(valence, core)
    f = (2./3.)*core.E*np.sum(lines['absorption']**2, axis=1)
    assert_allclose(f, core.P, atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='correlate_core'):
        adc_ops.core_valence(valence, adc_ee.solve(water, 2, ncvs=1, correlate_core=True, **common))


@pytest.mark.parametrize('triplet', [False, True])
def test_tracking_nonprefix_and_space_changes(water, triplet):
    tracker = (uadc_tracking.UADCTracker if triplet else adc_tracking.RADCTracker)(indices=(0,))
    adc = adc_ee.solve(water, 2, triplet=triplet, frozen=(0,), core_orbitals=(1, 3))
    assert tracker.update(adc).accepted
    assert tracker.update(adc).core_overlap > .999999
    other = adc_ee.solve(water, 2, triplet=triplet, frozen=(0,), core_orbitals=(1, 2))
    trial = tracker.update(other)
    assert not trial.accepted and trial.reason == 'CVS core space changed'
    with pytest.raises(ValueError, match='CVS model'):
        tracker.update(adc_ee.solve(water, 2, triplet=triplet, frozen=(0,)))


@pytest.mark.parametrize('frozen,core,fit,corr,both', [
    ((), (0,), False, False, False),
    ((0,), (1, 3), False, False, False),
    ((0,), (1, 3), True, True, True),
])
def test_singlet_derivatives(water, frozen, core, fit, corr, both, monkeypatch):
    # Compare a nuclear gradient and a symmetric AO perturbation against
    # reoptimized determinant energies without using any solver vectors.
    def forbidden(*args, **kwargs):
        raise AssertionError('host CVS derivative requested a device projector')

    monkeypatch.setattr(adc_ee._Space, 'device', forbidden)
    options = dict(frozen=frozen, correlate_core=corr, include_double_core=both)
    adc = adc_ee.solve(water, 2, core_orbitals=core, auxbasis='cc-pvdz-ri' if fit else None,
                       **options)
    result = radc_grad.kernel(adc)
    assert result.sector == 'CVS-EE' and result.backend == 'cpu'
    mol = water.mol
    v = np.random.default_rng(28).normal(size=(mol.nao, mol.nao))
    v = (v+v.T)/np.linalg.norm(v)
    d = np.zeros((mol.natm, 3))
    d[1, 1] = 1.

    def energy(h, field):
        m = mol.set_geom_(mol.atom_coords()+h*d, unit='Bohr', inplace=False)
        mf = scf.RHF(m)
        hcore = mf.get_hcore()+field*v
        mf.get_hcore = lambda *args, **kw: hcore
        mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-10)
        assert mf.converged
        det = independent(mf, 'ee', core, nroots=1, eri=_fit(m, fit), **options)
        return mf.e_tot+det.mp2+det.energy[0]

    def derivative(f):
        a, b = [(f(h)-f(-h))/(2*h) for h in (.0004, .0002)]
        return (4*b-a)/3

    assert_allclose(result.energy, energy(0., 0.), atol=2.e-10, rtol=0.)
    assert_allclose(result.gradient[1, 1], derivative(lambda h: energy(h, 0.)),
                    atol=2.e-7, rtol=0.)
    # Restricted response already includes both spins in a single AO matrix.
    assert result.dm1.shape == v.shape
    assert_allclose(np.vdot(result.dm1, mol.intor('int1e_ovlp')), mol.nelectron,
                    atol=2.e-9, rtol=0.)
    assert_allclose(np.vdot(result.dm1, v), derivative(lambda h: energy(0., h)),
                    atol=2.e-7, rtol=0.)
