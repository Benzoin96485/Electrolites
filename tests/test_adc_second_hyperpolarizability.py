"""Cubic response, explicit sums, finite fields and tensor covariance."""
from copy import copy
from itertools import permutations

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf
from scipy.spatial.transform import Rotation

from benchmarks import adc_df, adc_second_hyperpolarizability as bench, radc_cvs
from electrolites import adc_ee, adc_hyperpolarizability as beta
from electrolites import adc_second_hyperpolarizability as hp


@pytest.fixture(scope='module')
def water():
    return bench.ap.molecule('water')[0]


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_sums_and_derivatives(name, fit):
    row = bench.determinants(name, fit)
    assert row['ordered'] < 1.e-8 and row['field_relative'] < 1.e-7


def test_all_leg_permutations(water):
    u, v, w = .071+.01j, .04-.012j, -.021+.02j
    z = [-u-v-w, u, v, w]
    orders = tuple(permutations(range(4)))
    freq = [[z[j] for j in p[1:]] for p in orders]
    result = hp.run(water, freq, frozen=(0, 6), block_size=1, batch_size=1)
    assert result.metadata['orders'] == orders
    assert result.metadata['solves'][0] == (8, 6)
    assert result.connected.shape == result.normalization.shape == (24, 24, 3, 3, 3, 3)
    assert result.residual.shape == result.shifts.shape == (24, 24, 4)
    assert_allclose(result.shifts[0, 0], [-z[0], v+w, w, -v])
    gamma = result.gamma
    for i, p in enumerate(orders):
        assert_allclose(gamma[i], gamma[0].transpose(p), atol=1.e-11, rtol=0.)
    assert np.max(abs(gamma[0]-gamma[1])) > 1.e-5


def test_static_normalization_and_rotational_average(water):
    r = hp.run(water)
    assert r.backend == 'cpu' and r.metadata['dimension'] == 65
    assert r.metadata['solves'] == ((1, 1),)
    assert abs(r.normalization).max() > 1.
    assert_allclose(r.average, [-6.04509473108], atol=1.e-9, rtol=0.)
    for order in permutations(range(4)):
        assert_allclose(r.gamma[0], r.gamma[0].transpose(order), atol=1.e-12)
    # Integrate all four projections directly over the incident field direction.
    x, weights = np.polynomial.legendre.leggauss(5)
    x, phi = np.meshgrid(x, np.arange(9)*2.*np.pi/9., indexing='ij')
    radius = np.sqrt(1.-x**2)
    p = np.stack((radius*np.cos(phi), radius*np.sin(phi), x), axis=-1)
    for point in [r, hp.run(water, (.045, -.016j, .021+.011j))]:
        raw = np.einsum('ija,ijb,ijc,ijd,abcd->ij', p, p, p, p, point.gamma[0])
        assert_allclose(point.average[0], (weights/2.) @ raw.mean(axis=1), atol=1.e-11)


def test_processes_and_analytic_continuation(water):
    r = hp.run(water, list(bench.PROCESSES.values()))
    assert_allclose(r.average, [-6.04509473108, -5.96138210110, -5.96138210110,
                                -5.86306972410, -5.77091389378, -5.44354565220],
                    atol=1.e-9, rtol=0.)
    assert r.metadata['solves'] == ((1, 1), (3, 3), (3, 3), (2, 3), (5, 4), (4, 2))
    z = np.array([.078+.002j, .023-.016j, .031+.01j])
    a, b, c, d = hp.run(water, [z, -z, z.conjugate(), z.real*1j]).gamma
    assert_allclose(a, b, atol=1.e-12)
    assert_allclose(a.conj(), c, atol=1.e-12)
    assert_allclose(d.imag, 0., atol=1.e-12)
    assert np.max(abs(a.imag)) > .01


def test_rotation_and_signs(water):
    q = Rotation.from_rotvec([.33, -.2, .6]).as_matrix()
    xyz = water.mol.atom_coords(unit='Angstrom') @ q.T
    other = radc_cvs.reference([(water.mol.atom_symbol(i), x) for i, x in enumerate(xyz)])
    opts = dict(freq=(.0428, .0656+.011j, -.017), frozen=1)
    a = hp.run(water, **opts)
    b = hp.run(other, origin=[1.2, -.9, -2.2], **opts)
    ref = np.einsum('ia,jb,kc,ld,nabcd->nijkl', q, q, q, q, a.gamma)
    assert_allclose(b.gamma, ref, atol=1.e-8, rtol=0.)
    assert_allclose(b.dipole, q @ a.dipole, atol=1.e-9, rtol=0.)
    assert_allclose(a.average, b.average, atol=1.e-8, rtol=0.)
    mf = copy(water)
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[:, ::2] *= -1.
    c = hp.run(mf, origin='mass', **opts)
    for attr in ('connected', 'normalization'):
        assert_allclose(getattr(c, attr), getattr(a, attr), atol=1.e-12, rtol=0.)


@pytest.mark.parametrize('name', ['water', 'lih', 'h2', 'frozen'])
def test_dipole_operator_against_pair_density(name):
    mf, frozen = bench.ap.molecule(name)
    system = hp.ap._system(mf, 1, frozen=frozen, auxbasis=None, gpu=False, origin='mass',
                           block_size=4, batch_size=1, max_memory=None)
    reference = beta._Kernel(system)
    operator = hp._adc_ee_dipole.Operator(system.es, reference.mu)
    ns = len(system.singles)
    rng = np.random.default_rng(4091)

    def vector(code):
        shape = (3, ns+ns*ns)
        u = rng.normal(size=shape)+1j*rng.normal(size=shape)
        d = u[:, ns:].reshape((3,)+system.es.t2[0].shape)
        d[:] = d+d.transpose(0, 2, 1, 4, 3)
        if code == 's':
            d[:] = 0.
        elif code == 'd':
            u[:, :ns] = 0.
        return u

    for i, j in ('ss', 'dd', 'sd', 'ds', 'xx'):
        left, right = vector(i), vector(j)
        expected = reference.sandwich(left, right)
        actual = np.einsum('an,cbn->abc', hp._metric(system, left), operator.apply(right))
        assert_allclose(actual, expected, atol=1.e-11, rtol=0.)


def test_independent_fits_and_no_roots(water, monkeypatch):
    mf = scf.RHF(water.mol).density_fit(auxbasis=adc_df.JK).run(conv_tol=1.e-13)
    for fit in (False, True):
        levels = bench.tpa._columns(mf, (), 65, fit)
        freq = (.04, -.02, .01j)
        a, b = bench.explicit(*levels, freq)
        r = hp.run(mf, freq, auxbasis=adc_df.RI if fit else None)
        assert r.metadata['fitted'] is fit
        assert_allclose(r.connected[0], a, atol=1.e-10)
        assert_allclose(r.normalization[0], b, atol=1.e-10)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected ADC eigenvectors')

    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    assert hp.run(water).metadata['solves'] == ((1, 1),)


def test_inversion_and_real_poles(water):
    mf, _ = bench.ap.molecule('h2')
    assert_allclose(beta.run(mf).beta, 0., atol=1.e-12)
    assert abs(hp.run(mf).average[0]) > 1.
    e = adc_ee.solve(water, 1).E[0]
    bare = 2.*(water.mo_energy[5]-water.mo_energy[4])
    for triple in [(e, .01, .02), (e/2, e/2, .03), (-e/2, -e/2, .03),
                   (e/3, e/3, e/3), (.03, bare/2, bare/2)]:
        with pytest.raises(ValueError, match='move the threshold'):
            hp.run(water, triple)
        r = hp.run(water, np.asarray(triple)+.008j)
        assert np.isfinite(r.gamma).all()


@pytest.mark.parametrize('freq', [True, 'static', [], [None, 0, 1], [0.], [.1, .2],
                                  [[.1], [.2]], [np.nan, .02, .1], [np.inf, .02, 0.]])
def test_invalid_frequency(water, freq):
    with pytest.raises(ValueError, match='frequency triple'):
        hp.run(water, freq)


@pytest.mark.parametrize('options', [dict(max_memory=-1.), dict(batch_size=False),
                                      dict(block_size=0), dict(gpu='cpu'),
                                      dict(origin=np.ones(3, complex)), dict(origin=[0., 0.])])
def test_invalid_options(water, options):
    with pytest.raises((ValueError, TypeError)):
        hp.run(water, **options)


def test_memory_and_model(water):
    with pytest.raises(MemoryError, match='workspace'):
        hp.run(water, freq=np.zeros((128, 3)), max_memory=1.)
    with pytest.raises(TypeError, match='RHF'):
        hp.run(water.to_uhf())
