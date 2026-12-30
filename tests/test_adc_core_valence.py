"""Neutral frozen-core valence ↔ CVS-EE spectra on the host."""
from copy import copy
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import constants

from benchmarks.adc_core_valence import determinant_errors, valence, water
from benchmarks.adc_esa import ORIGIN
from benchmarks.adc_ops import real_space, reference, solver
from benchmarks.radc_cvs import reference as rhf
from electrolites import adc_ops


@pytest.fixture(scope='module', params=[0, 1], ids=['RHF', 'UHF'])
def sample(request):
    a = valence(reference(request.param), tuple(range(7)))
    b = adc_ops.core_states(a, ((0, 1), (0, 1)) if request.param else (0, 1))
    return a, b


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('fit', [False, True])
def test_determinants(charge, fit):
    # Six active alpha holes on the core side => same size as the
    # packed virtual triangle. Exercise the unambiguous EE unpacking.
    mf = reference(charge)
    a = valence(mf, tuple(range(5)), fit=fit)
    selected = ((0, 1), (0, 1)) if charge else (0, 1)
    c = adc_ops.core_states(a, selected, include_double_core=True)
    assert np.max(c.residual) < 1.e-8
    x = adc_ops.core_valence(a, c, 'all', origin=ORIGIN, multipoles=True,
                              semiclassical=True, return_density=True)
    delta = determinant_errors(mf, x, (2, 3, 4), fit=fit)
    assert max(delta.values()) < 1.e-6, delta
    assert x['backend'] == 'cpu' and len(x['energy']) == 9
    # Numerical current integrals, independent of AO moments and Fourier code.
    n = np.argmax(x['f_length'])
    check = real_space(mf.mol, x['energy'][n], x['transition_density'][n], ORIGIN)
    for key, value in check.items():
        assert_allclose(x[key][n], value, atol=2.e-7, rtol=0.)


def test_reverse_rates_and_grid(sample):
    a, c = sample
    x = adc_ops.core_valence(a, c, 'all', return_density=True)
    y = adc_ops.core_valence(a, c, 'all', direction='emission', return_density=True)
    assert_allclose(x['energy'], y['energy'])
    assert_allclose(x['energy'], c.E[x['final']]-a._adc_es.E[x['initial']])
    for key in ('transition_density', 'spin_transition_density'):
        assert_allclose(x[key], y[key].swapaxes(-2, -1), atol=2.e-14)
    spin = x['spin_transition_density']
    assert_allclose(spin.sum(axis=0), x['transition_density'], atol=1.e-14)
    assert_allclose(np.einsum('snpq,qp->sn', spin, a._scf.get_ovlp()), 0., atol=1.e-14)
    assert_allclose(x['dipole'], y['dipole'], atol=1.e-14)
    assert_allclose(x['velocity'], -y['velocity'], atol=1.e-14)
    assert np.linalg.norm(x['velocity']) > .1
    assert np.linalg.norm(x['transition_density']-y['transition_density']) > .1
    # Independent SI Einstein-A formula with angular frequency in rad/s.
    omega = y['energy_ev']*constants.e/constants.hbar
    dipole = y['dipole']*constants.e*constants.physical_constants['Bohr radius'][0]
    rate = omega**3*(dipole**2).sum(axis=1)/(3*np.pi*constants.epsilon_0
                                             * constants.hbar*constants.c**3)
    assert_allclose(y['rate_length_s'], rate, rtol=5.e-7)
    grid, p = np.linspace(500., 555., 5501), np.array([.3, 0., .7])
    for gauge in ('length', 'velocity'):
        assert_allclose(x['f_'+gauge], y['f_'+gauge], atol=1.e-13)
        linear = [adc_ops.polarized(y, axis, gauge=gauge) for axis in np.eye(3)]
        assert_allclose(np.mean(linear, axis=0), y['f_'+gauge], atol=1.e-13)
        line = y['rate_'+gauge+'_s']
        profile = adc_ops.xes_spectrum(y, grid, gauge=gauge, shift_ev=1., populations=p)
        assert_allclose(.01*profile.sum(), p[y['initial']] @ line, rtol=1.e-11)
        one = adc_ops.core_valence(a, c, 1, direction='emission')
        assert_allclose(.01*adc_ops.xes_spectrum(one, grid, gauge=gauge).sum(),
                        line[y['initial'] == 1].sum(), rtol=1.e-11)


def test_signed_orbitals_and_mo_order(sample):
    a, c = sample
    mf = copy(a._scf)
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[..., ::2] *= -1.
    if mf.mo_coeff.ndim == 3:
        mf.mo_coeff[1, :, 1::3] *= -1.
    b = valence(mf, tuple(range(7)))
    d = adc_ops.core_states(b, c.core_orbitals)
    opts = dict(multipoles=True, return_density=True, origin=ORIGIN)
    x = adc_ops.core_valence(a, c, 'all', **opts)
    y = adc_ops.core_valence(a, d, 'all', **opts)
    for key in x:
        if key.startswith(('f_', 'R_')):
            assert_allclose(x[key], y[key], atol=1.e-10)
    spin = x['spin_transition_density']
    sign = np.sign((spin*y['spin_transition_density']).sum(axis=(0, 2, 3)))
    assert_allclose(spin*sign[None, :, None, None], y['spin_transition_density'], atol=2.e-9)
    # A true permutation of frozen spectator MOs cannot be absorbed as signs.
    es = copy(c._adc_es)
    orbitals = np.array(es.mo_coeff_hf)
    orbitals[..., [2, 3]] = orbitals[..., [3, 2]]
    es.mo_coeff_hf = orbitals
    with pytest.raises(ValueError, match='canonical'):
        adc_ops.core_valence(a, replace(c, _adc_es=es))


def test_nonprefix_asymmetric_core():
    # Different alpha/beta selections, with an unselected lower hole
    # participating on both sides. The control enumerates determinants.
    mf = reference(1)
    spectators = (2, 3, 4, 5, 6)
    from benchmarks.uadc import native
    a, _ = native(mf, 'ee', ((1,)+spectators, (0,)+spectators))
    c = adc_ops.core_states(a, ((1,), (0,)), 3)
    x = adc_ops.core_valence(a, c, 'all', return_density=True, origin=ORIGIN, multipoles=True)
    delta = determinant_errors(mf, x, spectators)
    assert max(delta.values()) < 1.e-6, delta


def test_complete_groups():
    a = solver(rhf('Li 0 0 0; H 0 0 1.6'), 4, frozen=(0,))
    c = adc_ops.core_states(a, (0,), 4)
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.core_valence(a, c, core_indices=(0,))
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.core_valence(a, c, valence_indices=(0,), core_indices=(0, 2), group_degenerate=True)
    with pytest.raises(ValueError, match='incomplete'):
        adc_ops.core_valence(a, adc_ops.core_states(a, (0,), 2), group_degenerate=True)
    opts = dict(group_degenerate=True)
    x = adc_ops.core_valence(a, c, 'all', **opts)
    y = adc_ops.core_valence(a, c, 'all', direction='emission', **opts)
    assert x['initial_groups'] == y['final_groups'] and x['final_groups'] == y['initial_groups']
    assert 'dipole' not in x and 'velocity' not in y
    assert ((1, 2), (1, 2)) in zip(x['initial_groups'], x['final_groups'])
    for gauge in ('length', 'velocity'):
        for suffix in ('', '_tensor'):
            def summed(result):
                value = result['f_'+gauge+suffix]
                g = np.array(list(map(len, result['initial_groups'])))
                return value*g.reshape((-1,)+(1,)*(value.ndim-1))

            assert_allclose(summed(x), summed(y), atol=1.e-12)
    # Rotate both Pi pairs independently. Recompute the PySCF moments
    # in the rotated valence basis. The host core object has no ground X.
    es = copy(c._adc_es)
    es.U = es.U.copy()
    for roots, angle in ((a._adc_es, -.38), (es, .92)):
        u = roots.U[:, [1, 2]]
        if roots is a._adc_es:
            no, nv = roots._nocc, roots._nvir
            d = u[no*nv:].reshape(no, no, nv, nv, 2)
            gram = u.T @ u-.5*np.einsum('ijabk,ijbal->kl', d, d)
            u = u @ np.linalg.inv(np.linalg.cholesky(gram).T)
        b, s = np.cos(angle), np.sin(angle)
        roots.U[:, [1, 2]] = u @ np.array([[b, -s], [s, b]])
    a._adc_es.P, a._adc_es.X = a._adc_es.get_properties(4)
    z = adc_ops.core_valence(a, replace(c, _adc_es=es), 'all', **opts)
    for key in x:
        if key.startswith('f_'):
            assert_allclose(z[key], x[key], atol=1.e-11)
    grid = np.linspace(1., 100., 10001)
    with pytest.raises(ValueError, match='equal'):
        adc_ops.xes_spectrum(y, grid, populations=[0., .2, .8, 0.])
    line = adc_ops.xes_spectrum(y, grid, populations=[0., .5, .5, 0.])
    assert_allclose(line.sum()*(grid[1]-grid[0]), y['rate_length_s'][y['initial'] == 1].sum())


def test_physical_spaces_and_validation(sample):
    a, c = sample
    changed = copy(a)
    changed.mo_occ = np.array(a.mo_occ)
    changed.mo_occ[..., [0, -1]] = changed.mo_occ[..., [-1, 0]]
    with pytest.raises(ValueError, match='occupied HF'):
        adc_ops.core_states(changed, c.core_orbitals)
    with pytest.raises(ValueError, match='freeze every'):
        adc_ops.core_states(a, ((7,), (7,)) if a.mol.spin else (7,))
    for group in (0, (), (True,), (1, 1), (9,), (-1,), ((0,),)):
        with pytest.raises(ValueError):
            adc_ops.core_states(a, group)
    for value in (0, -1, 2.4, True, 100000):
        with pytest.raises(ValueError):
            adc_ops.core_states(a, c.core_orbitals, value)
    with pytest.raises(ValueError, match='spectators'):
        adc_ops.core_valence(valence(a._scf, tuple(range(6))), c)
    with pytest.raises(ValueError, match='CVS'):
        adc_ops.core_valence(a, a)
    for opts in [dict(initial=True), dict(initial=5), dict(initial='ALL'), dict(direction='xes'),
                 dict(initial=1, valence_indices=(0,)), dict(core_indices=(3,)),
                 dict(direction='emission', core_indices=(2,), initial=0),
                 dict(return_density=True, group_degenerate=True), dict(return_density=1)]:
        with pytest.raises(ValueError):
            adc_ops.core_valence(a, c, **opts)
    with pytest.raises(NotImplementedError, match='dipole'):
        adc_ops.core_valence(a, c, direction='emission', semiclassical=True)
    es = copy(c._adc_es)
    es.E = es.E*.001
    with pytest.raises(ValueError, match='above'):
        adc_ops.core_valence(a, replace(c, _adc_es=es))
    es = copy(c._adc_es)
    es.U = es.U.copy()
    es.U[-1, 0] += .2
    with pytest.raises(ValueError):
        adc_ops.core_valence(a, replace(c, _adc_es=es))
    es = copy(c._adc_es)
    es.t2 = ((tuple(2*v for v in es.t2[0]) if a.mol.spin else es.t2[0]*2), None)
    with pytest.raises(ValueError, match='ground amplitudes'):
        adc_ops.core_valence(a, replace(c, _adc_es=es))
    y = adc_ops.core_valence(a, c, 'all', direction='emission', core_indices=(1, 2))
    for p in (None, [1.], [0., .1, .6], [0., -.1, 1.1], [.1, .3, .6]):
        with pytest.raises(ValueError):
            adc_ops.xes_spectrum(y, [525.], populations=p)
    with pytest.raises(ValueError):
        adc_ops.xes_spectrum(adc_ops.core_valence(a, c), [525.])


def test_water_dipole_selection():
    x = water(False)
    assert x['absorption_ev'][0] == pytest.approx(529.721, abs=.001)
    assert x['absorption_ev'][1] == pytest.approx(532.083, abs=.001)
    assert x['f_velocity'][1] < 1.e-18
    assert x['f_semiclassical'][1] > 1.e-12


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('outcore', [False, True])
def test_host_secular_integrals(charge, outcore, monkeypatch):
    from electrolites import _adc_core_valence as cv
    mf = reference(charge)
    if outcore:
        mf._eri = None
    a = valence(mf, tuple(range(7)))
    project = cv._project
    seen = []

    def checked(es, eris, *args):
        # Strict mixed transitions need no vvvv particle ladder or
        # second-order doubles ground amplitudes.
        assert es.t2[1] is None
        for key in ('vvvv', 'vvvv_p', 'VVVV_p', 'vVvV_p'):
            assert getattr(eris, key, None) is None
        seen.append(es)
        return project(es, eris, *args)

    monkeypatch.setattr(cv, '_project', checked)
    c = adc_ops.core_states(a, ((0, 1), (0, 1)) if charge else (0, 1), nroots=1)
    assert seen == [c._adc_es] and not a._adc_es.approx_trans_moments
    x = adc_ops.core_valence(a, c, 'all', return_density=True, origin=ORIGIN, multipoles=True)
    delta = determinant_errors(mf, x, (2, 3, 4, 5, 6))
    assert max(delta.values()) < 1.e-7


def test_noninteracting_spectator_limit():
    # Keep canonical HF orbitals and orbital energies but turn off the
    # normal-ordered fluctuation potential in the post-HF problem.
    mf = rhf('O 0 0 0; H 0 .757 .586; H 0 -.757 .586')
    mf._eri = np.zeros_like(mf._eri)
    a = solver(mf, 1, frozen=(0,))
    b = adc_ops.core_states(a, (0,), 2)
    x = adc_ops.core_valence(a, b, return_density=True)
    # The initial singlet excites 4 -> 5. The final excitations are
    # 0 -> 5 and 0 -> 6. The one-electron operator connects only the
    # common-spectator pair and each spin contributes half its density.
    u, v = a._adc_es.U[6, 0], b.U[0, 0]
    assert_allclose(abs(u*v), 1., atol=1.e-14)
    density = -u*v*np.outer(mf.mo_coeff[:, 4], mf.mo_coeff[:, 0])
    assert_allclose(x['transition_density'][0], density, atol=1.e-14)
    for s in (0, 1):
        assert_allclose(x['spin_transition_density'][s, 0], .5*density, atol=1.e-14)
    assert_allclose(x['transition_density'][1], 0., atol=1.e-14)
    gap = mf.mo_energy[4]-mf.mo_energy[0]
    moment = mf.mo_coeff[:, 0] @ mf.mol.intor('int1e_r') @ mf.mo_coeff[:, 4]
    assert_allclose(x['energy'][0], gap, atol=1.e-14)
    assert_allclose(x['f_length'], [2*gap*(moment @ moment)/3, 0.], atol=1.e-14)
