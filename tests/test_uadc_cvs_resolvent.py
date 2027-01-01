"""Spin-conserving neutral CVS response, explicit channels and spin limits."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf
from pyscf.data.nist import HARTREE2EV

from benchmarks.radc_triplet import reference as rhf
from benchmarks.uadc import reference
from benchmarks.uadc_cvs_resolvent import EMPTY, PREFIX, RI, occupancy
from electrolites import adc_cvs_resolvent, adc_ee, adc_ops, adc_rixs
from electrolites import uadc_cvs_resolvent as response


@pytest.fixture(scope='module')
def doublet():
    return reference()


@pytest.mark.parametrize('core,frozen,both,fit,dim,nv', [
    (PREFIX, EMPTY, False, False, 60, 2),
    (((1, 3), (1,)), ((0, 6), (0, 5, 6)), False, True, 9, 1),
    (((1, 3), (1,)), ((0, 6), (0, 5, 6)), True, False, 11, 1)])
def test_all_spin_pairs(doublet, core, frozen, both, fit, dim, nv):
    exclude = tuple(tuple(sorted(a+b)) for a, b in zip(frozen, core))
    v = adc_ee.solve(doublet, nv, frozen=exclude, auxbasis=RI if fit else None)
    c = adc_ops.core_states(v, core, dim, include_double_core=both)
    x = np.asarray(c.E)[[0, 1, dim//2, -1]]*HARTREE2EV
    indices = list(reversed(range(nv)))
    data = adc_rixs.analyze(v, c, valence_indices=indices)
    result = response.analyze(v, core, x, gamma_ev=.28, valence_indices=indices,
                              include_double_core=both, origin=(1.2, -.3, .7), block_size=1)
    assert result.metadata['dimension'] == dim
    assert result.metadata['fitted'] == fit
    assert sum(result.metadata['block_sizes']) == dim
    assert result.spin_tensor.shape == (len(x), 1+nv, 2, 2, 3, 3)
    a = data['spin_absorption']
    b = np.concatenate((a[:, None], data['spin_emission']), axis=1)
    z = (x+.14j)/HARTREE2EV
    expected = np.einsum('pfcy,qcx,ic->ifpqyx', b, a, 1./(c.E-z[:, None]))
    assert_allclose(result.spin_tensor, expected, rtol=1.e-8, atol=1.e-10)
    assert_allclose(result.spin_tensor.sum(axis=(2, 3)), result.tensor, atol=1.e-13)
    assert_allclose(result.final, [-1]+indices)
    assert_allclose(result.final_ev, np.r_[0., v.E[indices]]*HARTREE2EV)
    for p in (None, np.array([1., 1j, 0.])/np.sqrt(2.)):
        spin = result.spin_xas(p)
        assert_allclose(spin, spin.swapaxes(1, 2), atol=1.e-12)
        assert np.linalg.eigvalsh(spin).min() > -1.e-12
        assert_allclose(spin.sum(axis=(1, 2)), result.xas(p), atol=1.e-12)
    pol = np.array([[1., 1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)
    for extra in (dict(loss_ev=[0., 2., 9., 15.], elastic=True),
                  dict(emission_ev=x-2., angle_deg=34.),
                  dict(emission_ev=x-2., polarization=pol),
                  dict(emission_ev=x-2., polarization=pol, orientational_average=True)):
        actual = result.spectrum(fwhm_ev=.3, **extra)
        other = adc_rixs.spectrum(data, x, gamma_ev=.28, fwhm_ev=.3, **extra)
        assert actual['units'] == other['units']
        assert_allclose(actual['total'], other['total'], rtol=1.e-8,
                        atol=other['total'].max()*1.e-10)


def test_determinants_and_unequal_virtuals(doublet):
    case = occupancy(doublet, ((6,), (5,)), ((0,), (0, 1)), True, True, False)
    assert max(case['errors'].values()) < 1.e-8


@pytest.mark.parametrize('both,fit', [(False, False), (True, True)])
def test_closed_shell_limit(both, fit):
    mf = rhf()
    x = [540., 545., 550.]
    opts = dict(gamma_ev=.4, ncvs=1, include_double_core=both, auxbasis=RI if fit else None)
    singlet = adc_cvs_resolvent.run(mf, x, nvalence=2, **opts)
    full = response.run(mf.to_uhf(), x, nvalence=6, **opts)
    assert_allclose(full.tensor[:, 0], singlet.tensor[:, 0], atol=1.e-10)
    assert_allclose(full.xas(), singlet.xas(), atol=1.e-10)
    for j in (1, 2):
        idx, = np.flatnonzero(abs(full.final_ev-singlet.final_ev[j]) < 1.e-8)
        expected, actual = singlet.tensor[:, j], full.tensor[:, idx]
        phase = np.sign(np.vdot(expected, actual).real)
        assert_allclose(actual, phase*expected, atol=1.e-10)
    # The first valence root is triplet-like. The resolved amplitudes
    # do not vanish separately, but their coherent sum does.
    assert abs(full.spin_tensor[:, 1]).max() > 1.e-3
    assert abs(full.tensor[:, 1]).max() < 1.e-10


def test_no_eigenvectors_and_spin_interference(doublet, monkeypatch):
    x = [398., 405., 410.]
    expected = response.run(doublet, x, ncvs=1, nvalence=2, gamma_ev=.4)

    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected eigensystem')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    monkeypatch.setattr(adc_ee, '_eigenpairs', prohibited)
    monkeypatch.setattr(adc_ops, 'core_states', prohibited)
    z = response.run(doublet, x, gamma_ev=.4, core_orbitals=PREFIX)
    assert_allclose(z.spin_tensor, expected.spin_tensor[:, :1], atol=1.e-12)
    assert_allclose(z.xas(), expected.xas(), atol=1.e-12)
    assert abs(np.trace(z.spin_xas(), axis1=1, axis2=2)-z.xas()).max() > 1.e-6
    with pytest.raises(ValueError, match='valence'):
        z.spectrum([0.], fwhm_ev=.25)
    with pytest.raises(ValueError, match='polarization'):
        z.spin_xas([1., 1., 0.])


def test_spin_inversion(doublet):
    mol = doublet.mol.copy()
    mol.spin = -1
    inverted = scf.UHF(mol)
    for field in ('mo_energy', 'mo_occ', 'mo_coeff'):
        setattr(inverted, field, getattr(doublet, field)[::-1].copy())
    inverted.converged = True
    inverted.e_tot = doublet.e_tot
    x = [398., 410.]
    a, b = [response.run(m, x, ncvs=1, gamma_ev=.4, nvalence=2)
            for m in (doublet, inverted)]
    assert_allclose(a.final_ev, b.final_ev, atol=1.e-10)
    assert_allclose(a.spin_xas(), b.spin_xas()[:, ::-1, ::-1], atol=1.e-12)
    for k in range(3):
        expected = a.spin_tensor[:, k]
        actual = b.spin_tensor[:, k, ::-1, ::-1]
        phase = 1. if k == 0 else np.sign(np.vdot(expected, actual).real)
        assert_allclose(actual, phase*expected, atol=1.e-11)


@pytest.mark.parametrize('opts', [
    dict(ncvs=None), dict(core_orbitals=PREFIX), dict(frozen=((0,), ())),
    dict(ncvs=None, core_orbitals=((0,), ())), dict(ncvs=None, core_orbitals=(0, 0)),
    dict(ncvs=None, core_orbitals=((0, 0), (0,))), dict(ncvs=None, core_orbitals=((1,), (4,))),
    dict(nvalence=False), dict(gamma_ev=0.), dict(gamma_ev=[.4]),
    dict(gpu=1), dict(include_double_core=1), dict(block_size=False), dict(auxbasis='')])
def test_controls(doublet, opts):
    params = dict(ncvs=1, gamma_ev=.4)
    params.update(opts)
    with pytest.raises((ValueError, TypeError)):
        response.run(doublet, [400.], **params)


def test_reference_and_budget(doublet):
    x = [401.]
    with pytest.raises(TypeError, match='UHF'):
        response.run(rhf(), x, gamma_ev=.35, ncvs=1)
    wrong = copy(doublet)
    wrong.mo_energy = doublet.mo_energy+.05
    with pytest.raises(ValueError, match='canonical'):
        response.run(wrong, x, gamma_ev=.35, ncvs=1)
    with pytest.raises(MemoryError, match='workspace'):
        response.run(doublet, x, gamma_ev=.35, ncvs=1, nvalence=2, max_memory=.001)
    v = adc_ee.solve(doublet, 2, frozen=1)
    with pytest.raises(ValueError, match='freeze'):
        response.analyze(v, ((1,), (0,)), x, gamma_ev=.35)
    with pytest.raises(ValueError, match='distinct'):
        response.analyze(v, ((0, 0), (0,)), x, gamma_ev=.35)
