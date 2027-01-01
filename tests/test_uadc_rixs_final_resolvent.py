"""Open-shell spin coherence, completeness of the final space and spin limits."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf
from pyscf.data.nist import HARTREE2EV

from benchmarks.radc_triplet import reference as rhf
from benchmarks.uadc import reference
from benchmarks.uadc_rixs_final_resolvent import PREFIX, RI, occupation
from electrolites import adc_ee, adc_ops, adc_rixs, adc_rixs_final_resolvent
from electrolites import uadc_cvs_resolvent as cvs
from electrolites import uadc_rixs_final_resolvent as response


@pytest.fixture(scope='module')
def doublet():
    return reference()


@pytest.mark.parametrize('both,fit,nc', [(False, False, 60), (True, True, 66)])
def test_all_cartesian_spin_components(doublet, both, fit, nc):
    aux = RI if fit else None
    v = adc_ee.solve(doublet, 104, frozen=1, auxbasis=aux)
    c = adc_ops.core_states(v, PREFIX, nroots=nc, include_double_core=both)
    x = c.E[[0, 1, -1]]*HARTREE2EV
    loss = np.r_[-1., 0., v.E[:3]*HARTREE2EV, 18., x.max()+1.]
    opts = dict(gamma_ev=.35, fwhm_ev=.24)
    full = response.run(doublet, x, loss, ncvs=1, auxbasis=aux, origin=(.4, -.6, 1.7),
                        include_double_core=both, block_size=1, frequency_block_size=3, **opts)
    assert full.metadata['core_dimension'] == nc
    assert full.metadata['final_dimension'] == 104
    assert full.metadata['final_sizes'] == (8, 9, 6, 72, 9)
    assert full.metadata['fitted'] == fit
    assert max(full.core_residual.max(), full.final_residual.max()) < 1.e-11
    data = adc_rixs.analyze(v, c)
    a = data['spin_absorption']
    b = np.concatenate((a[:, None], data['spin_emission']), axis=1)
    z = (x+.175j)/HARTREE2EV
    tensor = np.einsum('pfcy,qcx,ic->ifpqyx', b, a, 1./(c.E-z[:, None]))
    assert_allclose(full.spin_elastic_tensor, tensor[:, 0], atol=1.e-10, rtol=1.e-8)
    t = tensor[:, 1:].reshape(len(x), 104, 36)
    residues = t.conj()[..., :, None]*t[..., None, :]
    energy = v.E*HARTREE2EV
    lines = (.12/np.pi)/((loss[:, None]-energy)**2+.12**2)
    expected = np.einsum('jf,ifab->ijab', lines, residues)
    assert_allclose(full.spin_density, expected, atol=1.e-10, rtol=1.e-8)
    assert_allclose(full.spin_zeroth_moment, residues.sum(axis=1), atol=1.e-10, rtol=1.e-8)
    assert_allclose(full.spin_first_moment_ev, np.einsum('f,ifab->iab', energy, residues),
                    atol=1.e-9, rtol=1.e-8)
    assert np.linalg.eigvalsh(full.spin_density).min() > -1.e-10
    assert abs(full.spin_density.imag).max() > 1.e-6
    pol = np.array([[1., 1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)
    for p in (None, pol[0]):
        assert_allclose(full.spin_xas(p).sum(axis=(1, 2)), full.xas(p), atol=1.e-12)
    for analyzer in ({}, dict(polarization=pol), dict(polarization=pol, orientational_average=True),
                     dict(angle_deg=31.)):
        for elastic in (False, True):
            out = full.spin_spectrum(elastic=elastic, **analyzer)
            ref = adc_rixs.spectrum(data, x, loss, elastic=elastic, **opts, **analyzer)
            assert out['spin_pairs'] == ((0, 0), (0, 1), (1, 0), (1, 1))
            assert out['units'] == ref['units']
            assert_allclose(out['total'], ref['total'], rtol=1.e-8, atol=ref['total'].max()*1.e-9)
            assert_allclose(out['spin'], out['spin'].conj().swapaxes(-1, -2), atol=1.e-15)
            assert_allclose(out['diagonal']+out['interference'], out['total'], atol=1.e-15)
            assert not out['spin'][:, -1].any()
            assert np.linalg.eigvalsh(out['spin']).min() > -1.e-15


@pytest.mark.parametrize('both,fit', [(False, True), (True, False)])
def test_closed_shell_coherent_limit(both, fit):
    mf = rhf()
    x = [540., 545., 548.]
    y = [0., 3., 10., 13., 18.]
    opts = dict(gamma_ev=.4, fwhm_ev=.3, ncvs=1, include_double_core=both,
                auxbasis=RI if fit else None)
    singlet = adc_rixs_final_resolvent.run(mf, x, y, **opts)
    full = response.run(mf.to_uhf(), x, y, **opts)
    for name in ('elastic_tensor', 'density', 'zeroth_moment', 'first_moment_ev'):
        assert_allclose(getattr(full, name), getattr(singlet, name), atol=1.e-10, rtol=1.e-8)
    # Spin components couple to triplets. Their coherent sum cancels this pole.
    triplet = cvs.run(mf.to_uhf(), x, ncvs=1, gamma_ev=.4, include_double_core=both,
                      auxbasis=RI if fit else None, nvalence=1)
    narrow = response.run(mf.to_uhf(), x, triplet.final_ev[1:], **dict(opts, fwhm_ev=.0001))
    spec = narrow.spin_spectrum()
    assert spec['diagonal'].max() > 1.e-8
    assert spec['total'].max() < 1.e-6*spec['diagonal'].max()
    assert_allclose(spec['interference'], -spec['diagonal'], rtol=1.e-6, atol=1.e-14)


def test_spin_interchange_and_phase(doublet):
    mol = doublet.mol.copy()
    mol.spin = -1
    inverted = scf.UHF(mol)
    for field in ('mo_energy', 'mo_occ', 'mo_coeff'):
        setattr(inverted, field, getattr(doublet, field)[::-1].copy())
    inverted.mo_coeff[0][:, [0, 2, 5]] *= -1.
    inverted.mo_coeff[1][:, [1, 3, 6]] *= -1.
    inverted.converged = True
    inverted.e_tot = doublet.e_tot
    x = [398., 410.]
    opts = dict(gamma_ev=.4, fwhm_ev=.3, ncvs=1)
    a, b = [response.run(m, x, emission_ev=[390., 395., 398.], **opts)
            for m in (doublet, inverted)]
    idx = np.arange(36).reshape(4, 9)[::-1].ravel()
    for name in ('spin_density', 'spin_first_moment_ev', 'spin_zeroth_moment'):
        assert_allclose(getattr(a, name), getattr(b, name)[..., idx, :][..., idx], atol=2.e-10)
    assert_allclose(a.spin_xas(), b.spin_xas()[:, ::-1, ::-1], atol=1.e-12)
    assert_allclose(a.spin_elastic_tensor, b.spin_elastic_tensor[:, ::-1, ::-1], atol=1.e-11)
    pol = np.array([[1., 1j, 0.], [0., 1j, 1.]])/np.sqrt(2.)
    out = a.spin_spectrum(polarization=pol, elastic=True)
    for i, w in enumerate(x):
        cut = response.run(doublet, [w], w-a.emission_ev, frequency_block_size=1, **opts)
        other = cut.spin_spectrum(polarization=pol, elastic=True)
        assert_allclose(other['spin'][0], out['spin'][i], atol=1.e-15)


def test_unequal_occupations_and_crossed_spectra(doublet):
    row = occupation(doublet, ((1, 3), (1,)), ((0, 6), (0, 5, 6)), True, True, False)
    assert (row['core_dimension'], row['final_dimension']) == (11, 8)
    assert row['overlapping']
    assert max(row['errors'].values()) < 1.e-9


def test_empty_spin_and_empty_valence(doublet):
    opts = dict(gamma_ev=.4, fwhm_ev=.3)
    full = response.run(doublet, [396.], [0., 5.],
                        core_orbitals=((0,), (0, 1, 2, 3)), **opts)
    assert full.metadata['final_sizes'] == (8, 0, 6, 0, 0)
    assert full.spin_spectrum()['total'].max() > 0.
    h = rhf('hydrogen').to_uhf()
    empty = response.run(h, [26.], [0., 1.], ncvs=1, include_double_core=True, **opts)
    assert empty.metadata['final_dimension'] == 0
    assert not empty.spin_spectrum()['spin'].any()
    assert empty.spin_spectrum(elastic=True)['total'].max() > 0.


def test_no_eigenvectors_and_limits(doublet, monkeypatch):
    def prohibited(*args, **kwargs):
        raise AssertionError('unexpected eigensystem')

    monkeypatch.setattr(adc_ee, 'solve', prohibited)
    monkeypatch.setattr(adc_ee, '_eigenpairs', prohibited)
    monkeypatch.setattr(adc_ops, 'core_states', prohibited)
    x = [398., 406.]
    opts = dict(gamma_ev=.4, core_orbitals=PREFIX)
    a = response.run(doublet, x, [2.], fwhm_ev=1.e8, **opts)
    assert_allclose(a.spin_density[:, 0]*(.5e8*np.pi), a.spin_zeroth_moment,
                    rtol=1.e-10, atol=1.e-12)
    with pytest.raises(ValueError, match='polarization'):
        a.spin_xas([1., 2., 0.])
    with pytest.raises(ValueError, match='angle'):
        a.spin_spectrum(angle_deg=-1.)
    with pytest.raises(MemoryError, match='full UADC'):
        response.run(doublet, x, np.arange(101), fwhm_ev=.3, max_memory=1., **opts)
    with pytest.raises(TypeError, match='UHF'):
        response.run(rhf(), x, [1.], fwhm_ev=.2, **opts)


@pytest.mark.parametrize('changes', [
    dict(gamma_ev=0.), dict(fwhm_ev=True), dict(fwhm_ev=[.3]), dict(ncvs=None),
    dict(core_orbitals=PREFIX), dict(ncvs=None, core_orbitals=((0,), ())),
    dict(ncvs=None, core_orbitals=(0, 0)), dict(frozen=((0,), ())),
    dict(gpu='yes'), dict(frequency_block_size=0), dict(incident_block_size=True),
    dict(include_double_core=2), dict(auxbasis=''), dict(emission_ev=[390.])])
def test_options(doublet, changes):
    opts = dict(gamma_ev=.4, fwhm_ev=.3, ncvs=1)
    opts.update(changes)
    with pytest.raises((TypeError, ValueError)):
        response.run(doublet, [398.], [5.], **opts)
