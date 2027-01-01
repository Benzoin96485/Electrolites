"""Spin projections, signed interference and independent EE-ADC(2) controls."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks.adc_soc import explicit, reference
from electrolites import adc_ee, adc_ops, adc_population, adc_soc, uadc_population


def _solve(mf, n=3, **options):
    return tuple(adc_ee.solve(mf, n, triplet=t, **options) for t in (False, True))


def _rotate(adc, q, moments=True):
    data = copy(adc)
    es = data._adc_es = copy(adc._adc_es)
    data.U = es.U = es.U @ q

    def transform(x):
        return np.einsum('in,ipq->npq', q, x)

    if moments:
        data.X = es.X = (tuple(map(transform, es.X)) if hasattr(es, 'triplet_dimension')
                         else transform(es.X))
    return data


@pytest.fixture(scope='module')
def roots():
    return _solve(reference())


@pytest.fixture(scope='module')
def water(roots):
    return adc_soc.densities(*roots)


@pytest.mark.parametrize('name,frozen,fit', [
    ('water', (), False), ('water', (0, 1), True),
    ('water', (0, 6), False), ('hydrogen', (), True),
])
def test_explicit(name, frozen, fit):
    mf = reference(name)
    a, b = _solve(mf, 1 if name == 'hydrogen' else 3, frozen=frozen,
                  auxbasis='cc-pvdz-ri' if fit else None)
    dm = adc_soc.densities(a, b)
    err = explicit(mf, dm, frozen, fit)
    assert err['density'] < 1.e-9
    assert err['scf']['soc'] < 1.e-12


def test_reference_and_ordered_states(roots, water):
    s, t = roots
    assert water.labels[4:7] == ((4, 1, 1), (4, 1, 0), (4, 1, -1))
    occ = s.mol.nelectron//2
    overlap = s._scf.get_ovlp()
    state = adc_population.solve(s)[0]
    triplet = uadc_population.solve(t)[0]
    assert_allclose(water.reference, state.ground.sum(axis=0), atol=1.e-11)
    assert_allclose(water.mean_density('scf'), s._scf.make_rdm1(), atol=1.e-11)
    assert_allclose(water.density(0, 0, relative=True), 0., atol=1.e-14)
    for i, st, k in ((1, state, 0), (5, triplet, 3)):
        # The subtracted ISR operator restores the MP2 ground correction
        # on every diagonal. Absolute PySCF matrices carry it on SS only.
        correction = (1.-water.metadata['singles_weight'][k])*(
            st.ground-.5*s._scf.make_rdm1())
        assert abs(correction).max() > 1.e-5
        assert_allclose(water.density(i, i)[[0, 1], [0, 1]], st.excited+correction, atol=1.e-10)
        assert_allclose(water.density(0, i)[[0, 1], [0, 1]], st.dm_0k, atol=1.e-10)
    for i, j, adc in ((1, 2, s), (5, 8, t)):
        dm = adc_ops.transition_density(adc, 0, 1, spin_resolved=True)
        assert_allclose(water.density(i, j)[[0, 1], [0, 1]], dm, atol=1.e-10)
    # M=0 has zero longitudinal T-T spin density. Both the spin-flip
    # blocks and the M=+1 longitudinal component remain nonzero.
    x = water.density(5, 8)
    assert_allclose(x[0, 0], x[1, 1], atol=1.e-14)
    z = water.density(4, 7)
    assert np.linalg.norm(z[0, 0]-z[1, 1]) > .1
    for i, (_, _, m) in enumerate(water.labels):
        dm = water.density(i, i)
        assert_allclose(np.einsum('sspq,pq->s', dm, overlap), [occ+m, occ-m], atol=1.e-9)
    for i, j in ((4, 5), (5, 6)):
        assert_allclose(np.einsum('pq,pq', water.density(i, j)[1, 0], overlap),
                        np.sqrt(2.), atol=1.e-10)
    assert_allclose(water.density(4, 6), 0., atol=1.e-14)
    assert_allclose(water.density(4, 7), water.density(7, 4).transpose(1, 0, 3, 2), atol=1.e-14)


def test_zero_coupling_and_origin(roots, water):
    s, t = roots
    z = np.zeros((3, s.mol.nao, s.mol.nao))
    result = water.interact(z)
    order = np.argsort(result.spin_free[1:])
    assert_allclose(result.oscillator_strengths, np.r_[s.P, t.P.repeat(3)][order], atol=1.e-12)
    assert len(result.grouped()['energy']) == 6
    moved = water.mix(origin=[9., -5., 7.])
    direct = water.mix()
    assert_allclose(direct.unmixed_dipoles, moved.unmixed_dipoles, atol=2.e-12)
    assert_allclose(direct.oscillator_strengths, moved.oscillator_strengths, atol=2.e-12)
    assert_allclose(direct.socc_cm, direct.socc_cm.T, atol=1.e-11)
    assert_allclose(direct.socc_cm.diagonal(), 0., atol=1.e-11)
    assert_allclose(direct.weights.sum(axis=0), 1., atol=1.e-13)
    assert_allclose(direct.weights.sum(axis=1), [1]*4+[3]*3, atol=1.e-13)
    assert_allclose(direct.vectors.conj().T @ direct.hamiltonian @ direct.vectors,
                    np.diag(direct.energies), atol=1.e-12)
    assert_allclose(direct.levels_cm, nist.HARTREE2WAVENUMBER*(
        direct.energies-direct.energies[0]), atol=1.e-12)



def test_borrowed_intensity_has_two_amplitudes(water):
    """Order lambda^2 against perturbing the initial and final states separately."""
    rng = np.random.default_rng(218)
    z = rng.normal(scale=.001, size=(3, water.mol.nao, water.mol.nao))
    z -= z.swapaxes(1, 2).copy()
    result = water.interact(z)
    so, mu = result.soc, result.unmixed_dipoles
    k, e = 4, result.spin_free
    t = slice(k, k+3)
    a = mu[:, 0, :k] @ (so[:k, t]/(e[k]-e[:k, None]))
    b = (so[0, k:]/(-e[k:])) @ mu[:, k:, t]
    expected = 2./3.*e[k]*np.linalg.norm(a+b)**2
    assert abs(np.linalg.norm(a+b)**2 - np.linalg.norm(a)**2 - np.linalg.norm(b)**2) > 1.e-8
    assert np.linalg.norm(a) > 1.e-4 and np.linalg.norm(b) > 1.e-4
    # Averaging +/- removes the cubic correction. Sum the entire T1 group.
    v = []
    for step in (-.002, .002):
        mixed = water.interact(z*step)
        assert min(mixed.weights[k, 1:4]) > .99999
        v.append(mixed.oscillator_strengths[:3].sum()/step**2)
    assert_allclose(np.mean(v), expected, atol=1.e-11, rtol=1.e-6)


def test_lines_and_linear_polarization(water):
    result = water.mix()
    bands = result.grouped()
    assert_allclose(bands['f_ss']+bands['f_tt']+bands['f_interference'], bands['f_length'],
                    atol=2.e-14)
    assert np.max(abs(bands['f_interference'])) > 1.e-9
    assert_allclose(bands['f_length_tensor'].trace(axis1=1, axis2=2)/3., bands['f_length'],
                    atol=2.e-14)
    unit = np.array([.36, -.48, .80])
    p = adc_ops.polarized(bands, unit)
    f = 2.*(result.energies[1:]-result.energies[0])*abs(unit @ result.dipoles[:, 0, 1:])**2
    assert_allclose(p, [f[np.array(group)-1].sum() for group in bands['groups']], atol=2.e-14)
    grid = np.linspace(0., 25., 10001)
    spectrum = adc_ops.spectrum(bands, grid, fwhm_ev=.1)
    assert_allclose(np.trapezoid(spectrum, grid), result.oscillator_strengths.sum(), atol=1.e-10)


@pytest.mark.parametrize('sector', [0, 1])
def test_sign_and_moment_mismatch(roots, water, sector):
    signs = np.array([-1., 1., -1.])
    pair = list(roots)
    pair[sector] = _rotate(roots[sector], np.diag(signs))
    result = adc_soc.mix(*pair, mean_field='average')
    ref = water.mix(mean_field='average')
    phase = np.ones(len(ref.spin_free))
    if sector:
        phase[4:] = signs.repeat(3)
    else:
        phase[1:4] = signs
    assert_allclose(result.soc, phase[:, None]*ref.soc*phase, rtol=0., atol=2.e-13)
    assert_allclose(result.unmixed_dipoles, phase[:, None]*ref.unmixed_dipoles*phase, atol=1.e-12)
    assert_allclose(result.oscillator_strengths, ref.oscillator_strengths, atol=2.e-11)
    pair[sector] = _rotate(roots[sector], np.diag(signs), moments=False)
    with pytest.raises(ValueError, match='signed ADC'):
        adc_soc.densities(*pair)


def test_signed_orbitals(roots, water):
    s, _ = roots
    other = copy(s._scf)
    other.mo_coeff = other.mo_coeff.copy()
    other.mo_coeff[:, 1::2] *= -1
    t = adc_ee.solve(other, 3, triplet=True)
    result = adc_soc.mix(s, t)
    assert_allclose(result.socc_cm, water.mix().socc_cm, atol=2.e-8)
    assert_allclose(result.grouped()['f_length'], water.mix().grouped()['f_length'], atol=1.e-10)


@pytest.mark.parametrize('triplet', [False, True])
def test_degenerate_window_and_rotation(triplet):
    mf = reference('ammonia' if triplet else 'lih')
    opts = dict(frozen=int(triplet))
    count = 2 if triplet else 6
    s, t = _solve(mf, count, **opts)
    a = t if triplet else s
    assert len(a.E) == count+1
    ref = adc_soc.mix(s, t)
    q = np.eye(len(a.E))
    q[-2:, -2:] = [[.6, -.8], [.8, .6]]
    rotated = _rotate(a, q)
    other = adc_soc.mix(s, rotated) if triplet else adc_soc.mix(rotated, t)
    assert_allclose(ref.energies, other.energies, atol=2.e-11)
    for key in ('f_length', 'f_length_tensor', 'f_interference', 'f_ss', 'f_tt'):
        assert_allclose(ref.grouped()[key], other.grouped()[key], atol=1.e-9)
    # Summed SOC norms into a repeated parent, never individual signed entries.
    sub = slice(-2, None) if triplet else slice(count, count+2)
    assert_allclose(np.linalg.norm(ref.socc_cm[sub]), np.linalg.norm(other.socc_cm[sub]),
                    atol=1.e-9)
    if not triplet:
        cut = adc_ee.solve(mf, count, verify_count=False, **opts)
        with pytest.raises(ValueError, match='incomplete'):
            adc_soc.densities(cut, t)


@pytest.mark.parametrize('reflect', [False, True])
def test_rigid_transform(water, reflect):
    rot = Rotation.from_rotvec([.8, -.5, .4]).as_matrix()
    if reflect:
        rot[0] *= -1
    xyz = water.mol.atom_coords(unit='Angstrom') @ rot + [.2, -.6, .9]
    mf = reference(atom=[(water.mol.atom_symbol(i), row) for i, row in enumerate(xyz)])
    transformed = adc_soc.run(mf, 3)
    ref = water.mix()
    assert_allclose(transformed.socc_cm, ref.socc_cm, atol=1.e-6, rtol=0.)
    assert_allclose(transformed.energies, ref.energies, atol=1.e-9, rtol=0.)
    assert_allclose(transformed.grouped()['f_length'], ref.grouped()['f_length'], atol=1.e-9)


def test_guards(water, roots):
    s, t = roots
    n = s.mol.nao
    with pytest.raises(ValueError, match='positions'):
        water.density(0, -1)
    with pytest.raises(TypeError, match='boolean'):
        water.density(0, 1, relative=1)
    with pytest.raises(ValueError, match='origin'):
        water.mix(origin=[1., np.nan, 3.])
    with pytest.raises(ValueError, match='nondegenerate'):
        water.mix().grouped(tol=10.)
    with pytest.raises(ValueError, match='nonnegative'):
        water.mix().grouped(tol=-1.)
    for z in (np.ones((3, n, n)), np.zeros((3, n, n), complex),
              np.full((3, n, n), np.nan), np.zeros((3, n, n+1))):
        with pytest.raises(ValueError, match='antisymmetric'):
            water.interact(z)
    with pytest.raises(ValueError, match='mean_field'):
        water.mix(mean_field='custom')
    with pytest.raises(ValueError, match='one-electron'):
        water.mix(mean_field='mp2', method='1e')
    with pytest.raises(ValueError, match='method'):
        water.mix(method='amfi')
    with pytest.raises(ValueError, match='GPU SOMF'):
        water.mix(method='rijk', somf_device='gpu')
    with pytest.raises(ValueError, match='exchange-fitting'):
        water.mix(method='rijk')
    with pytest.raises(TypeError, match='singlets'):
        adc_soc.mix(t, s)
    with pytest.raises(TypeError, match='RHF'):
        adc_soc.run(s._scf.to_uhf(), 2)
    with pytest.raises(TypeError, match='verify_count'):
        adc_soc.mix(s, t, verify_count='no')
    with pytest.raises(TypeError, match='projected'):
        adc_soc.mix(s, adc_ee.solve(s._scf.to_uhf(), 2))
    with pytest.raises(ValueError, match='frozen'):
        adc_soc.mix(s, adc_ee.solve(s._scf, 2, frozen=1, triplet=True))
    with pytest.raises(ValueError, match='correlation fit'):
        adc_soc.mix(s, adc_ee.solve(s._scf, 2, auxbasis='cc-pvdz-ri', triplet=True))
    with pytest.raises(ValueError, match='geometry'):
        adc_soc.mix(s, adc_ee.solve(reference('lih'), 1, triplet=True))
    unloaded = copy(t)
    unloaded._adc_es = copy(t._adc_es)
    unloaded._adc_es.approx_trans_moments = True
    with pytest.raises(ValueError, match='approx_trans_moments'):
        adc_soc.densities(s, unloaded)
