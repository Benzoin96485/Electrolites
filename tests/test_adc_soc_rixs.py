"""Neutral resonant SOC-RIXS. Signed paths, projection, parity and degeneracy."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV

from benchmarks.adc_soc import _interaction_matrices
from benchmarks.adc_soc_rixs import (P_SHELL, _ordered, _resolvent, argon_space, explicit,
                                     reference, roots)
from electrolites import adc_ee, adc_rixs, adc_soc_rixs


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.fixture(scope='module')
def parents(water):
    return roots(water, (), (0,), 3, 2)


@pytest.fixture(scope='module')
def oxygen(parents):
    return adc_soc_rixs.transitions(*parents)


@pytest.fixture(scope='module')
def argon():
    return reference(basis='6-31g', atom='Ar 0 0 0')


@pytest.fixture(scope='module')
def shell(argon):
    return roots(argon, argon_space(argon), P_SHELL, 1, 1)


@pytest.mark.parametrize('fit', [True, False])
def test_two_core_holes_with_frozen_spectators(water, fit):
    frozen = (0, 6)
    solves = roots(water, frozen, (1, 2), 2, 2, fit=fit, both=True)
    data = adc_soc_rixs.transitions(*solves)
    errors = explicit(water, data, frozen, fit)
    assert errors['energy'] < 1.e-10 and errors['dipole'] < 1.e-10
    for field in ('1e', 'scf', 'mp2', 'average'):
        assert errors[field]['tensor_relative'] < 1.e-9
        assert errors[field]['map_relative'] < 1.e-9


def test_one_reference_and_two_energy_zeros(water, oxygen):
    # Amplify the ground shift so independently zeroing either block
    # or dropping initial-state mixing fails by a visible margin.
    scale = 100.
    result = oxygen.mix(soc_scale=scale, somf_device='cpu', degeneracy_tol=1.e-11)
    e, d, iv, ic, ns = _ordered(water, oxygen, (), False)
    so, mu = _interaction_matrices(water, (), d, 'scf', ns)
    h = np.diag(e)+scale*so
    hv, hc = h[np.ix_(iv, iv)], h[np.ix_(ic, ic)]
    ev, ec = np.linalg.eigvalsh(hv), np.linalg.eigvalsh(hc)
    assert abs(ev[0]) > 1.e-3
    assert abs(np.linalg.eigvalsh(h[np.ix_(np.r_[0, ic], np.r_[0, ic])])[0]-ev[0]) > 1.e-3
    assert_allclose(result['ground_shift'], ev[0], atol=1.e-12)
    assert_allclose(result['valence_hamiltonian'], hv, rtol=0., atol=1.e-11)
    assert_allclose(result['core_hamiltonian'], hc, rtol=0., atol=1.e-11)
    assert_allclose(result['valence_energy'], ev[1:]-ev[0], rtol=0., atol=1.e-11)
    assert_allclose(result['core_energy'], ec-ev[0], rtol=0., atol=1.e-11)
    incident = ec[0]*HARTREE2EV+np.array([-.1, .05, 1.5])
    errors = _resolvent(hv, hc, -mu[:, iv][:, :, ic], result, incident, .2)
    assert max(errors.values()) < 1.e-9


def test_zero_soc_recovers_signed_spin_free_spectrum(parents, oxygen):
    old = adc_rixs.analyze(parents[0], parents[2])
    result = oxygen.mix(soc_scale=0., somf_device='cpu')
    assert result['metadata']['verified_count']
    assert result['ground_shift'] == 0.
    assert result['reference_energy'] == parents[0].scf_energy+parents[0].e_corr
    assert len(result['core_labels']) == 8 and len(result['valence_labels']) == 13
    assert (0, 0, 0) not in result['core_labels']
    x = old['core_energy']*HARTREE2EV
    opts = dict(gamma_ev=.3, elastic=True)
    baseline, value = (adc_rixs.amplitudes(r, x, **opts)['tensor'] for r in (old, result))
    back = np.einsum('vf,ifyx->ivyx', result['valence_vectors'], value)
    assert_allclose(back[:, :4], baseline, atol=1.e-11)
    assert_allclose(back[:, 4:], 0., atol=1.e-13)
    for elastic in (True, False):
        maps = [adc_rixs.spectrum(r, x, np.linspace(0., 23., 90), elastic=elastic,
                                  gamma_ev=.3, fwhm_ev=.2, angle_deg=35.) for r in (old, result)]
        for key in ('total', 'direct', 'interference'):
            assert_allclose(maps[0][key], maps[1][key], rtol=1.e-10, atol=1.e-20)


def test_even_parity_spin_flip_and_cancellation(shell):
    result = adc_soc_rixs.analyze(*shell, somf_device='cpu')
    assert tuple(map(len, result['core_groups'])) == (5, 3, 1, 3)
    assert tuple(map(len, result['valence_groups'])) == (3, 1)
    assert_allclose(result['valence_triplet_weight'], [1., 1., 1., 0.], atol=1.e-12)
    a, b = result['absorption'], result['emission']
    g = result['core_groups']
    assert_allclose(a[list(g[0]+g[2])], 0., atol=1.e-11)
    # Each bright J=1 group separately mediates spin flips. Their
    # opposite residues cancel in the constant-denominator limit.
    residues = [np.einsum('fcy,cx->fyx', b[:3, list(group)], a[list(group)])
                for group in (g[1], g[3])]
    assert np.linalg.norm(residues[0]) > 1.e-4
    assert_allclose(residues[0]+residues[1], 0., atol=1.e-12)
    x = result['core_energy'][[5, 9]]*HARTREE2EV
    tensor = adc_rixs.amplitudes(result, x, gamma_ev=.4, elastic=True)['tensor']
    for scalar in (tensor[:, 0], tensor[:, -1]):
        assert_allclose(scalar, scalar[:, :1, :1]*np.eye(3), atol=1.e-10)
    spin_flip = tensor[:, 1:4]
    assert_allclose(spin_flip+spin_flip.swapaxes(-1, -2), 0., atol=1.e-10)
    crossed = (abs(spin_flip[:, :, 1, 0])**2).sum(axis=1)
    assert crossed.min() > .01
    assert_allclose(crossed[0], crossed[1], rtol=1.e-9)


def test_odd_parity_and_finite_elastic_signal(argon):
    result = adc_soc_rixs.run(argon, 1, 1, frozen=argon_space(argon, odd=True),
                               core_orbitals=P_SHELL, somf_device='cpu')
    x = result['core_energy']*HARTREE2EV
    amp = adc_rixs.amplitudes(result, x, gamma_ev=.4, elastic=True)
    assert abs(amp['tensor'][:, 0]).max() > .1
    assert_allclose(amp['tensor'][:, 1:], 0., atol=1.e-11)
    assert_allclose(result['emission'], 0., atol=1.e-12)


def _rotate(adc, q):
    other = copy(adc)
    es = other._adc_es = copy(adc._adc_es)
    other.U = es.U = es.U @ q
    other.X = es.X = (tuple(np.einsum('in,ipq->npq', q, x) for x in es.X)
                      if isinstance(es.X, (tuple, list)) else np.einsum('in,ipq->npq', q, es.X))
    return other


def test_parent_rotations_and_origin(shell):
    rng = np.random.default_rng(465)
    changed = [_rotate(p, np.linalg.qr(rng.normal(size=(len(p.E),)*2))[0]) for p in shell]
    opts = dict(mean_field='average', somf_device='cpu')
    a = adc_soc_rixs.analyze(*shell, **opts)
    b = adc_soc_rixs.analyze(*changed, **opts, origin=[.5, -.25, -.3])
    assert_allclose(a['core_energy'], b['core_energy'], atol=1.e-11)
    for key in ('valence_triplet_weight', 'core_triplet_weight'):
        assert_allclose(a[key], b[key], atol=1.e-11)
    x = np.array([261.25, 262., 263.16])
    maps = [adc_rixs.spectrum(r, x, [0., 39., 42.], elastic=True, gamma_ev=.2,
                              fwhm_ev=.2) for r in (a, b)]
    for key in ('total', 'direct', 'interference'):
        assert_allclose(maps[0][key], maps[1][key], rtol=2.e-9, atol=1.e-20)


def test_complex_unitary_rotations_and_group_widths(shell):
    result = adc_soc_rixs.analyze(*shell, somf_device='cpu')
    rng = np.random.default_rng(230)

    def rotation(name):
        q = np.eye(len(result[name+'_energy']), dtype=complex)
        for group in result[name+'_groups']:
            z = rng.normal(size=(2, len(group), len(group)))
            q[np.ix_(group, group)] = np.linalg.qr(z[0]+1j*z[1])[0]
        return q

    v, c = rotation('valence'), rotation('core')
    emission = result['emission'].transpose(2, 0, 1)
    rotated = dict(result, absorption=c.conj().T @ result['absorption'],
                   emission=(v.conj().T @ emission @ c).transpose(1, 2, 0))
    x, loss = [261., 262., 263.], [39., 42.]
    gamma = np.repeat([.2, .3, .4, .5], [5, 3, 1, 3])
    width = [.15, .15, .15, .22]
    p = ([1., 0., 0.], np.array([1., 1j, 0.])/np.sqrt(2.))
    a, b = (adc_rixs.amplitudes(r, x, gamma_ev=gamma)['tensor'] for r in (result, rotated))
    assert_allclose(np.einsum('vf,ivyx->ifyx', v.conj(), a), b, atol=1.e-12)
    maps = [adc_rixs.spectrum(r, x, loss, gamma_ev=gamma, fwhm_ev=width, polarization=p)
            for r in (result, rotated)]
    for key in ('total', 'direct', 'interference'):
        assert_allclose(maps[0][key], maps[1][key], rtol=1.e-11, atol=1.e-22)
    with pytest.raises(ValueError, match='constant within'):
        adc_rixs.amplitudes(result, x, gamma_ev=np.r_[.1, gamma[1:]])
    with pytest.raises(ValueError, match='constant within'):
        adc_rixs.spectrum(result, x, loss, gamma_ev=gamma, fwhm_ev=[.1, .15, .15, .22])


def test_asymmetric_windows_and_independent_fits(water):
    result = adc_soc_rixs.run(water, 3, 2, valence_triplets=1, core_triplets=1, ncvs=1,
                               auxbasis='cc-pvdz-ri', method='rijk',
                               somf_auxbasis='def2-universal-jkfit',
                               verify_count=False)
    assert result['metadata']['fitted'] and not result['metadata']['verified_count']
    assert result['metadata']['somf_auxbasis'] == 'def2-universal-jkfit'
    assert result['emission'].shape == (6, 5, 3)
    assert result['absorption'].shape == (5, 3)
    assert result['core_orbitals'] == (0,)
    assert np.isfinite(result['emission']).all()


def test_inconsistent_reference_is_rejected(parents):
    for name in ('scf_energy', 'e_corr'):
        other = copy(parents[2])
        setattr(other, name, getattr(other, name)-.05)
        with pytest.raises(ValueError, match='reference'):
            adc_soc_rixs.transitions(*parents[:2], other, parents[3], verify_count=False)


def test_crossed_and_incompatible_windows(water, parents):
    with pytest.raises(ValueError, match='exceed'):
        adc_soc_rixs.transitions(*roots(water, (0, 6), (1, 3), 2, 2, both=True))
    correlated = [adc_ee.solve(water, 2, triplet=t, ncvs=1, correlate_core=True)
                  for t in (False, True)]
    with pytest.raises(ValueError, match='correlate_core=False'):
        adc_soc_rixs.transitions(*parents[:2], *correlated)
    changed = roots(water, (), (0,), 1, 1, fit=True)
    with pytest.raises(ValueError, match='correlation fit'):
        adc_soc_rixs.transitions(*parents[:2], *changed[2:], verify_count=False)
    with pytest.raises(TypeError, match='canonical RHF'):
        adc_soc_rixs.run(water.to_uhf(), 1, 1, ncvs=1)
    with pytest.raises(ValueError, match='select core_orbitals'):
        adc_soc_rixs.run(water, 1, 1)
    with pytest.raises(ValueError, match='frozen'):
        adc_soc_rixs.run(water, 1, 1, ncvs=1, frozen=1)


def test_incomplete_parent_group(argon, shell):
    with pytest.warns(RuntimeWarning, match='degenerate'):
        partial = adc_ee.solve(argon, 1, frozen=argon_space(argon), core_orbitals=P_SHELL,
                               verify_count=False)
    with pytest.raises(ValueError, match='incomplete|degenerate'):
        adc_soc_rixs.transitions(*shell[:2], partial, shell[3])


def test_operator_and_group_guards(oxygen):
    n = oxygen.mol.nao
    z = np.zeros((3, n, n))
    for bad in (True, -1., np.inf, np.nan, 1j):
        with pytest.raises(ValueError, match='soc_scale'):
            oxygen.interact(z, soc_scale=bad)
        with pytest.raises(ValueError, match='degeneracy'):
            oxygen.interact(z, degeneracy_tol=bad)
    with pytest.raises(ValueError, match='unique mixed ground'):
        oxygen.interact(z, degeneracy_tol=.5)
    with pytest.raises(ValueError, match='antisymmetric'):
        oxygen.interact(z+1.)
    with pytest.raises(ValueError, match='mean-field'):
        oxygen.mix(method='1e', mean_field='average')
    with pytest.raises(ValueError, match='exceed'):
        oxygen.mix(soc_scale=1.e6, somf_device='cpu')


@pytest.mark.parametrize('reflection', [False, True])
def test_complex_analyzer_follows_molecule_with_independent_mo_signs(water, oxygen, reflection):
    rng = np.random.default_rng(349)
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if reflection:
        rot[0] *= -1
    xyz = water.mol.atom_coords(unit='Angstrom') @ rot + [.2, -.6, .9]
    mf = reference(atom=[(water.mol.atom_symbol(i), row) for i, row in enumerate(xyz)])
    changed = []
    for cvs in (False, True):
        for triplet in (False, True):
            signed = copy(mf)
            signed.mo_coeff = mf.mo_coeff*rng.choice([-1, 1], size=len(mf.mo_occ))
            root = adc_ee.solve(signed, 2 if cvs else 3, triplet=triplet, frozen=0 if cvs else 1,
                                ncvs=1 if cvs else None)
            changed.append(root)
    opts = dict(mean_field='average', somf_device='cpu', soc_scale=100.)
    a = oxygen.mix(**opts)
    b = adc_soc_rixs.analyze(*changed, origin=[0., 0., 0.], **opts)
    assert_allclose(a['core_energy'], b['core_energy'], atol=1.e-9, rtol=0.)
    p = np.array([[1., 1j, 2.], [1j, 2., 1.]])/np.sqrt(6.)
    x = a['core_energy'][::2]*HARTREE2EV
    loss = np.r_[0., a['valence_energy'][::2]*HARTREE2EV]
    maps = [adc_rixs.spectrum(r, x, loss, gamma_ev=.4, fwhm_ev=.3, elastic=True,
                              polarization=pol) for r, pol in ((a, p), (b, p @ rot))]
    peak = maps[0]['total'].max()
    for key in ('total', 'direct', 'interference'):
        assert_allclose(maps[0][key]/peak, maps[1][key]/peak, atol=2.e-8, rtol=0.)
