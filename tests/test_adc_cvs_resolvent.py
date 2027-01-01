"""Full-space singlet XAS and two-photon response on small molecules."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.data.nist import HARTREE2EV

from benchmarks.adc_cvs_resolvent import occupation
from benchmarks.radc_triplet import reference
from electrolites import adc_cvs_resolvent as response
from electrolites import adc_ee, adc_ops, adc_rixs


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.mark.parametrize('frozen,core,dimension,both,fit', [
    ((), (0,), 18, False, False), ((), (0,), 21, True, True),
    ((0, 6), (1, 2), 6, False, True), ((0, 6), (1, 2), 9, True, False)])
def test_complete_eigensystem(water, frozen, core, dimension, both, fit):
    aux = 'cc-pvdz-ri' if fit else None
    v = adc_ee.solve(water, 2, frozen=tuple(sorted(frozen+core)), auxbasis=aux)
    c = adc_ee.solve(water, dimension, frozen=frozen, core_orbitals=core,
                     include_double_core=both, auxbasis=aux)
    x = np.r_[c.E[0]-.03, c.E[0], c.E[1]+.01, c.E[-1]]*HARTREE2EV
    z = response.analyze(v, core, x, include_double_core=both, gamma_ev=.24,
                         origin=(1.2, -.6, .9), valence_indices=[1, 0], block_size=1)
    d = adc_rixs.analyze(v, c, valence_indices=[1, 0])
    tensor = adc_rixs.amplitudes(d, x, gamma_ev=.24, elastic=True)['tensor']
    assert_allclose(z.tensor, tensor, rtol=2.e-9, atol=1.e-10)
    assert_allclose(z.final, [-1, 1, 0])
    assert_allclose(z.final_ev, np.r_[0., v.E[::-1]]*HARTREE2EV)
    assert z.residual.max() < 1.e-12
    assert z.metadata['dimension'] == dimension
    assert z.metadata['fitted'] == fit
    lines = .12/np.pi/((x[:, None]-c.E*HARTREE2EV)**2+.12**2)
    assert_allclose(z.xas(), lines @ c.P, rtol=1.e-9, atol=1.e-12)
    assert_allclose(z.tensor[:, 0], z.tensor[:, 0].swapaxes(1, 2), atol=2.e-12)
    assert np.all(np.linalg.eigvalsh(z.tensor[:, 0].imag) > -1.e-10)
    pol = np.array([[1., -1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)
    for options in ({}, dict(polarization=pol), dict(polarization=pol, orientational_average=True),
                    dict(angle_deg=33.)):
        for elastic in (False, True):
            widths = [.3, .4, .5] if elastic else [.4, .5]
            axes = dict(loss_ev=[-1., 0., 5., 8., 12., 19., 2*x.max()]) if elastic else dict(
                emission_ev=x-8.)
            opts = dict(elastic=elastic, fwhm_ev=widths, **options, **axes)
            actual = z.spectrum(block_size=1, **opts)
            expected = adc_rixs.spectrum(d, x, gamma_ev=.24, **opts)
            assert actual['units'] == expected['units']
            assert actual['final_groups'] == expected['final_groups']
            atol = expected['total'].max()*1.e-10
            assert_allclose(actual['total'], expected['total'], rtol=1.e-8, atol=atol)
            if elastic:
                assert not actual['total'][:, -1].any()


def test_independent_spin_basis(water):
    row = occupation(water, (0, 6), (1, 2), True, True, False)
    assert max(row['errors'].values()) < 1.e-8


def test_xas_has_no_core_or_valence_eigenvectors(water, monkeypatch):
    x = [540., 544., 545.]
    full = response.run(water, x, gamma_ev=.4, ncvs=1, nvalence=2, auxbasis='cc-pvdz-ri')

    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected eigenvector solve')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    monkeypatch.setattr(adc_ee, '_eigenpairs', prohibited)
    monkeypatch.setattr(adc_ops, 'core_states', prohibited)
    elastic = response.run(water, x, gamma_ev=.4, core_orbitals=[0], auxbasis='cc-pvdz-ri')
    assert elastic.tensor.shape == (3, 1, 3, 3)
    assert_allclose(elastic.tensor, full.tensor[:, :1], atol=1.e-12)
    assert_allclose(elastic.xas(), full.xas(), atol=1.e-13)
    assert elastic.spectrum([0.], fwhm_ev=.2, elastic=True)['total'].max() > 0.
    with pytest.raises(ValueError, match='valence'):
        elastic.spectrum([0.], fwhm_ev=.2)
    for p in ([1., 2., 3.], [1., 0.], [1., 0., np.nan], ['x', 'y', 'z']):
        with pytest.raises(ValueError, match='polarization'):
            elastic.xas(p)


def test_last_occupied_hydrogen():
    mf = reference('hydrogen')
    for both, dim in ((False, 1), (True, 2)):
        c = adc_ee.solve(mf, dim, ncvs=1, include_double_core=both)
        x = np.r_[c.E[0]-.01, c.E[0], c.E[-1]+.01]*HARTREE2EV
        sol = response.run(mf, x, gamma_ev=.4, ncvs=1, include_double_core=both)
        assert sol.metadata['dimension'] == dim
        lines = .2/np.pi/((x[:, None]-c.E*HARTREE2EV)**2+.2**2)
        assert_allclose(sol.xas(), lines @ c.P, rtol=1.e-10, atol=1.e-12)


def test_final_multiplet_and_stale_amplitudes():
    mf = reference('lih')
    v = adc_ee.solve(mf, 2, frozen=1)
    x = [56., 57.]
    opts = dict(gamma_ev=.25)
    with pytest.raises(ValueError, match='degenerate'):
        response.analyze(v, (0,), x, valence_indices=[1], **opts)
    z = response.analyze(v, (0,), x, **opts)
    assert z.final_groups == ((-1,), (0,), (1, 2))
    with pytest.raises(ValueError, match='constant'):
        z.spectrum([5.], fwhm_ev=[.2, .3, .2])
    assert z.spectrum([5.], fwhm_ev=[.2, .3, .3])['total'].min() > 0.
    with pytest.raises(ValueError, match='freeze'):
        response.analyze(v, (1,), x, **opts)
    es = v._adc_es
    es.t1 = (es.t1[0]+.01, es.t1[1])
    with pytest.raises(ValueError, match='amplitudes'):
        response.analyze(v, (0,), x, **opts)


@pytest.mark.parametrize('opts', [
    dict(gamma_ev=0.), dict(gamma_ev=np.inf), dict(gamma_ev=[.5]), dict(gamma_ev=True),
    dict(nvalence=True), dict(nvalence=-1), dict(block_size=0), dict(gpu='yes'),
    dict(include_double_core=1), dict(auxbasis=''), dict(ncvs=None), dict(frozen=[0]),
    dict(core_orbitals=(2,)), dict(ncvs=None, core_orbitals=(3, 3)), dict(max_memory=np.nan)])
def test_controls(water, opts):
    options = dict(gamma_ev=.4, ncvs=1)
    options.update(opts)
    with pytest.raises((ValueError, TypeError)):
        response.run(water, [540.], **options)


def test_physical_checks(water):
    opts = dict(gamma_ev=.4, ncvs=1)
    with pytest.raises(MemoryError, match='workspace'):
        response.run(water, [540.], **opts, max_memory=1.e-5)
    with pytest.raises(TypeError, match='RHF'):
        response.run(water.to_uhf(), [540.], **opts)
    other = copy(water)
    other.mo_energy = water.mo_energy+.1
    with pytest.raises(ValueError, match='canonical'):
        response.run(other, [540.], **opts)
    with pytest.raises(ValueError, match='degenerate orbital'):
        response.run(reference('hf'), [25.], gamma_ev=.35, core_orbitals=(3,))
    for x in ([], [-1.], [np.nan, 2.]):
        with pytest.raises(ValueError):
            response.run(water, x, **opts)


def test_preflight_before_valence(water, monkeypatch):
    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected valence solve')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    with pytest.raises(MemoryError, match='workspace'):
        response.run(water, [540.], ncvs=1, gamma_ev=.3, nvalence=2, max_memory=.001)
    with pytest.raises(ValueError, match='positive'):
        response.run(water, [540.], ncvs=1, gamma_ev=-.4, nvalence=2)
    mf = copy(water)
    mf.converged = False
    with pytest.raises(RuntimeError, match='converge'):
        response.run(mf, [540.], ncvs=1, gamma_ev=.3, nvalence=2)


def test_independent_scf_fit_and_mo_signs(water):
    mf = water.density_fit(auxbasis='def2-universal-jkfit').run(
        conv_tol=1.e-13, conv_tol_grad=1.e-10)
    x = [540., 544., 545.]
    v = adc_ee.solve(mf, 2, frozen=1)
    expected = response.analyze(v, [0], x, gamma_ev=.4)
    assert not expected.metadata['fitted']
    # Only the intermediate calculation now sees reversed MO phases.
    new = copy(mf)
    new.mo_coeff = mf.mo_coeff.copy()
    new.mo_coeff[:, ::2] *= -1.
    v._scf = new
    shifted = response.analyze(v, [0], x, gamma_ev=.4, origin='charge')
    assert_allclose(shifted.tensor, expected.tensor, atol=1.e-12, rtol=1.e-12)
    other = response.run(new, x, ncvs=1, gamma_ev=.4, auxbasis='cc-pvdz-ri')
    assert other.metadata['fitted']
    assert np.max(abs(other.xas()-expected.xas())) > 1.e-7


def test_rotation_of_degenerate_final_pair():
    mf = reference('lih')
    v = adc_ee.solve(mf, 3, frozen=1)
    x = [56., 57.]
    base = response.analyze(v, (0,), x, gamma_ev=.25)
    es = v._adc_es
    columns = es.U[:, [1, 2]]
    no, nv = es._nocc, es._nvir
    d = columns[no*nv:].reshape(no, no, nv, nv, 2)
    gram = columns.T @ columns-.5*np.einsum('ijabk,ijbal->kl', d, d)
    rot = np.array([[.8, -.6], [.6, .8]])
    e, u = np.linalg.eigh(gram)
    es.U = es.U.copy()
    es.U[:, [1, 2]] = columns @ ((u/np.sqrt(e)) @ u.T) @ rot
    es.P, es.X = es.get_properties(3)
    other = response.analyze(v, (0,), x, gamma_ev=.25)
    expected = np.einsum('ij,nixy->njxy', rot, base.tensor[:, 2:])
    assert_allclose(other.tensor[:, 2:], expected, atol=1.e-11)
    opts = dict(fwhm_ev=.2, loss_ev=np.linspace(2., 15., 25), angle_deg=80.)
    assert_allclose(other.spectrum(**opts)['total'], base.spectrum(**opts)['total'],
                    atol=1.e-23, rtol=1.e-12)


def test_valence_above_first_core_level(water):
    # Selecting a shallow occupied orbital deliberately breaks the assumed ordering.
    v = adc_ee.solve(water, 4, frozen=[4])
    with pytest.raises(ValueError, match='must exceed'):
        response.analyze(v, (4,), [20.], gamma_ev=.4)


def test_out_of_core_intermediate_and_frequency_slices(water, monkeypatch):
    x = np.array([540., 545., 555.])
    opts = dict(ncvs=1, gamma_ev=.4)
    ref = response.run(water, x, **opts)
    original = response.radc_ao2mo.transform_integrals_outcore
    calls = []

    def transform(adc):
        calls.append(adc.max_memory)
        return original(adc)

    monkeypatch.setattr(response.radc_ao2mo, 'transform_integrals_outcore', transform)
    parts = [response.run(water, grid, max_memory=1., **opts).tensor
             for grid in (x[:1], x[1:])]
    assert calls == [1., 1.]
    assert_allclose(np.concatenate(parts), ref.tensor, rtol=1.e-12, atol=1.e-12)


def test_interleaved_holes_and_explicit_final_selection(water):
    frozen, core = (0, 6), (1, 3)
    v = adc_ee.solve(water, 2, frozen=(0, 1, 3, 6))
    c = adc_ee.solve(water, 9, frozen=frozen, core_orbitals=core, include_double_core=True)
    assert v.E[0] < c.E[0] < v.E[1]
    x = c.E*HARTREE2EV
    with pytest.raises(ValueError, match='must exceed'):
        response.analyze(v, core, x, gamma_ev=.25, include_double_core=True)
    a = response.analyze(v, core, x, gamma_ev=.25, include_double_core=True, valence_indices=[0])
    d = adc_rixs.analyze(v, c, valence_indices=[0])
    t = adc_rixs.amplitudes(d, x, gamma_ev=.25, elastic=True)['tensor']
    assert_allclose(a.tensor, t, atol=1.e-10, rtol=1.e-9)
