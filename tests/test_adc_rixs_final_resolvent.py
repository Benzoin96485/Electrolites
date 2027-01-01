"""Two complex shifts, singlet completeness and physical limits of resonant RIXS."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.data.nist import HARTREE2EV

from benchmarks.adc_rixs_final_resolvent import _occupation
from benchmarks.radc_triplet import reference
from electrolites import adc_cvs_resolvent as cvs, adc_ee, adc_ops, adc_rixs
from electrolites import adc_rixs_final_resolvent as response


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.mark.parametrize('frozen,both,fit,nc,nf', [
    ((), False, False, 18, 44), ((), True, True, 21, 44),
    ((1, 6), True, False, 5, 9), ((1, 6), False, True, 4, 9)])
def test_complete_spectral_sum(water, frozen, both, fit, nc, nf):
    aux = 'cc-pvdz-ri' if fit else None
    core = (0,)
    v = adc_ee.solve(water, nf, frozen=core+frozen, auxbasis=aux)
    c = adc_ee.solve(water, nc, frozen=frozen, core_orbitals=core,
                     include_double_core=both, auxbasis=aux)
    x = HARTREE2EV*np.r_[c.E[0], c.E[1]-.004, c.E[-1]]
    lost = v.E*HARTREE2EV
    y = np.r_[-1., 0., lost, x.max()+1.]
    opts = dict(gamma_ev=.38, fwhm_ev=.27)
    result = response.run(water, x, y, core_orbitals=core, frozen=frozen, auxbasis=aux,
                          include_double_core=both, block_size=1, origin=(.3, -.8, 1.2),
                          incident_block_size=2, frequency_block_size=6, **opts)
    assert result.metadata['core_dimension'] == nc
    assert result.metadata['final_dimension'] == nf
    assert result.metadata['fitted'] == fit
    assert max(result.core_residual.max(), result.final_residual.max()) < 1.e-11
    data = adc_rixs.analyze(v, c)
    old = adc_rixs.amplitudes(data, x, gamma_ev=.38, elastic=True)['tensor']
    assert_allclose(result.elastic_tensor, old[:, 0], atol=1.e-10, rtol=1.e-9)
    a = old[:, 1:].reshape(len(x), nf, 9)
    residues = a[:, :, :, None].conj()*a[:, :, None, :]
    lines = (.135/np.pi)/((y[:, None]-lost)**2+.135**2)
    assert_allclose(result.density, np.einsum('jf,ifab->ijab', lines, residues),
                    atol=2.e-10, rtol=1.e-8)
    assert_allclose(result.zeroth_moment, residues.sum(axis=1), atol=1.e-10, rtol=1.e-9)
    assert_allclose(result.first_moment_ev, np.einsum('f,ifab->iab', lost, residues),
                    atol=1.e-9, rtol=1.e-9)
    assert_allclose(result.density, result.density.conj().swapaxes(-1, -2), atol=1.e-13)
    assert np.linalg.eigvalsh(result.density).min() > -1.e-11
    if not frozen:
        assert abs(result.density.imag).max() > 1.e-6
    xas = (.19/np.pi)/((x[:, None]-c.E*HARTREE2EV)**2+.19**2) @ c.P
    assert_allclose(result.xas(), xas, rtol=1.e-9, atol=1.e-12)
    pol = np.array([[1., -1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)
    for options in ({}, dict(polarization=pol), dict(polarization=pol, orientational_average=True),
                    dict(angle_deg=33.)):
        for elastic in (False, True):
            actual = result.spectrum(elastic=elastic, **options)
            expected = adc_rixs.spectrum(data, x, y, elastic=elastic, **opts, **options)
            assert actual['units'] == expected['units']
            assert_allclose(actual['total'], expected['total'], rtol=1.e-8,
                            atol=expected['total'].max()*1.e-10)
            assert not actual['total'][:, -1].any()


def test_interleaved_occupations_and_crossing(water):
    row = _occupation(water, (0, 6), (1, 3), True, True, False)
    assert row['overlapping']
    assert max(row['errors'].values()) < 1.e-9


def test_broad_limit_and_degenerate_residue():
    mf = reference('lih')
    opts = dict(ncvs=1, gamma_ev=.4)
    x = [55., 57.]
    old = cvs.run(mf, x, nvalence=2, **opts)
    assert old.final_groups == ((-1,), (0,), (1, 2))
    a = old.tensor[:, 2:].reshape(len(x), 2, 9)
    residue = np.einsum('ifa,ifb->iab', a.conj(), a)
    narrow = response.run(mf, x, [old.final_ev[2]], fwhm_ev=.0001, **opts)
    assert_allclose(narrow.density[:, 0]*(.00005*np.pi), residue, rtol=1.e-7,
                    atol=abs(residue).max()*1.e-7)
    broad = response.run(mf, x, [0., 5.], fwhm_ev=1.e8, **opts)
    for j in range(2):
        assert_allclose(broad.density[:, j]*(.5e8*np.pi), broad.zeroth_moment,
                        rtol=1.e-10, atol=1.e-13)
    assert_allclose(broad.first_moment_ev, narrow.first_moment_ev, atol=1.e-12)


def test_emission_grid_and_orbital_phases(water, monkeypatch):
    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected ADC eigenvector solve')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    monkeypatch.setattr(adc_ee, '_eigenpairs', prohibited)
    monkeypatch.setattr(adc_ops, 'core_states', prohibited)
    opts = dict(ncvs=1, gamma_ev=.4, fwhm_ev=.3)
    x = np.array([540., 544., 545.])
    y = np.array([522., 531., 543.])
    mf = copy(water)
    mf.mo_coeff = water.mo_coeff*np.array([-1., 1., -1., -1., 1., -1., 1.])
    full = response.run(mf, x, emission_ev=y, frequency_block_size=1, **opts)
    assert full.loss_ev is None
    assert_allclose(full.emission_ev, y)
    for i, w in enumerate(x):
        cut = response.run(water, [w], w-y, **opts)
        assert cut.emission_ev is None
        assert_allclose(cut.density[0], full.density[i], atol=1.e-12)
        assert_allclose(cut.spectrum(elastic=True)['total'][0],
                        full.spectrum(elastic=True)['total'][i], atol=1.e-16)
    pol = np.array([1., 1j, 0.])/np.sqrt(2.)
    expected = cvs.run(water, x, ncvs=1, gamma_ev=.4)
    assert_allclose(full.xas(pol), expected.xas(pol), atol=1.e-13)


@pytest.mark.parametrize('both', [False, True])
def test_empty_valence(both):
    mf = reference('hydrogen')
    opts = dict(gamma_ev=.4, ncvs=1, include_double_core=both)
    x, y = [26., 27.], [0., 5.]
    full = response.run(mf, x, y, fwhm_ev=.2, **opts)
    assert full.metadata['final_dimension'] == 0
    assert not full.zeroth_moment.any() and not full.first_moment_ev.any()
    assert not full.density.any() and not full.spectrum()['total'].any()
    ref = cvs.run(mf, x, **opts).spectrum(y, fwhm_ev=.2, elastic=True)
    assert_allclose(full.spectrum(elastic=True)['total'], ref['total'], atol=1.e-14)


def test_complex_schur_metric_and_optical_identity():
    rng = np.random.default_rng(569)
    a = rng.normal(size=(3, 3))
    a = a+a.T
    gap = np.array([1., 1., 2.])
    c = rng.normal(size=(3, 3))
    g = np.array([[2., -1., 0.], [-1., 2., 0.], [0., 0., .5]])
    h = np.block([[a, c.T @ g], [c, np.diag(gap)]])
    metric = np.eye(6)
    metric[3:, 3:] = g
    f = rng.normal(size=(6, 9))+1j*rng.normal(size=(6, 9))
    shifts = [1.+.01j, 2.+.1j]
    tiles = [(c, g @ c, gap, f[3:], g @ f[3:])]
    result, err, y = cvs._shifted(a, f[:3], tiles, shifts, 9)
    assert np.max(err) < 1.e-10
    for i, z in enumerate(shifts):
        solution = np.linalg.solve(h-z*np.eye(6), f)
        expected = f.conj().T @ metric @ solution
        assert_allclose(y[i], solution[:3], atol=1.e-11)
        assert_allclose(result[i, 0], expected, atol=1.e-11)
        density = (result[i, 0]-result[i, 0].conj().T)/(2j)
        assert_allclose(density, z.imag*(solution.conj().T @ metric @ solution), atol=1.e-11)


@pytest.mark.parametrize('changes', [
    dict(gamma_ev=-.3), dict(gamma_ev=True), dict(fwhm_ev=np.nan), dict(fwhm_ev=0.),
    dict(fwhm_ev=True), dict(fwhm_ev=[.3]), dict(loss_ev=None), dict(loss_ev=[np.inf]),
    dict(emission_ev=[530.]), dict(incident_block_size=0), dict(frequency_block_size=True),
    dict(block_size=1.5), dict(include_double_core=1), dict(auxbasis=[]), dict(gpu='yes'),
    dict(ncvs=None), dict(core_orbitals=(1,)), dict(frozen=(0,)), dict(max_memory=np.inf)])
def test_options(water, changes):
    opts = dict(ncvs=1, gamma_ev=.4, fwhm_ev=.2, loss_ev=[0.])
    opts.update(changes)
    with pytest.raises((ValueError, TypeError)):
        response.run(water, [540.], **opts)


def test_preflight_and_analyzer(water, monkeypatch):
    opts = dict(ncvs=1, gamma_ev=.4, fwhm_ev=.2)
    result = response.run(water, [540.], [0., 1.], **opts)
    for change in (dict(angle_deg=200.), dict(device='invalid'), dict(elastic=2),
                   dict(orientational_average=1), dict(polarization=[[1., 0.], [1., 0.]])):
        with pytest.raises(ValueError):
            result.spectrum(**change)

    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected integral transformation')

    monkeypatch.setattr(cvs, '_system', prohibited)
    with pytest.raises(MemoryError, match='full RIXS response'):
        response.run(water, [540.], np.arange(1000), max_memory=.5, **opts)
    with pytest.raises(TypeError, match='RHF'):
        response.run(water.to_uhf(), [540.], [10.], **opts)
    with pytest.raises(ValueError, match='degenerate orbital'):
        response.run(reference('hf'), [25.], [5.], core_orbitals=(3,), gamma_ev=.3, fwhm_ev=.2)
