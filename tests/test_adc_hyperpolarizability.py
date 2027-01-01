"""Independent checks of the RHF singlet ADC/ISR first hyperpolarizability."""
from copy import copy
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import scf
from scipy.spatial.transform import Rotation

from benchmarks import adc_df, adc_hyperpolarizability as bench, radc_cvs
from electrolites import adc_ee, adc_hyperpolarizability as hp


@pytest.fixture(scope='module')
def water():
    return bench.ap.molecule('water')[0]


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_explicit_sums_and_fields(name, fit):
    row = bench.determinants(name, fit)
    assert row['tensor'] < 1.e-8 and row['field'] < 2.e-6


def test_responsefun_reference(water):
    # Original complex response expression with a 1e-9 solver tolerance.
    r = hp.run(water, (.5, .5), damping=.01)
    assert r.backend == 'cpu' and r.metadata['dimension'] == 65
    assert r.metadata['orders'] == tuple(permutations(range(3)))
    assert r.terms.shape == (1, 6, 3, 3, 3)
    assert r.shifts.shape == r.residual.shape == (1, 6, 2)
    assert_allclose(r.parallel, [-5.831754917160431-2.910675463334427j], atol=1.e-8, rtol=0.)
    assert_allclose(r.shifts[0, 0], [1.+.01j, .5+.01j])
    direct = hp.run(water, (.5+.01j, .5+.01j))
    assert_allclose(direct.shifts[0, 0], [1.+.02j, .5+.01j])
    assert max(abs(direct.parallel-r.parallel)) > .01


def test_all_leg_permutations(water):
    u, v = .073+.01j, .028+.016j
    w = -u-v
    options = dict(block_size=1, batch_size=1, frozen=(0, 6))
    r = hp.run(water, [(u, v), (v, u), (w, u), (w, v), (v, w), (u, w)], **options)
    a, b, c, d, e, f = r.beta
    assert_allclose(b, a.transpose(0, 2, 1), atol=1.e-11, rtol=0.)
    assert_allclose(c, a.transpose(2, 0, 1), atol=1.e-11, rtol=0.)
    assert_allclose(d, a.transpose(1, 0, 2), atol=1.e-11, rtol=0.)
    assert_allclose(e, a.transpose(1, 2, 0), atol=1.e-11, rtol=0.)
    assert_allclose(f, a.transpose(2, 1, 0), atol=1.e-11, rtol=0.)
    assert np.max(abs(a-b)) > 1.e-6


def test_conjugation_and_analytic_continuation(water):
    u, v = .071+.01j, .024-.019j
    pairs = [(u, v), (-u, -v), (u.conjugate(), v.conjugate()), (.2j, .13j), (0., 0.)]
    r = hp.run(water, pairs)
    assert r.metadata['solves'] == (6, 6, 6, 3, 1)
    a, b, c, d, e = r.beta
    assert_allclose(a, b, atol=1.e-11)
    assert_allclose(a.conj(), c, atol=1.e-11)
    assert_allclose(d.imag, 0., atol=1.e-12)
    for p in permutations(range(3)):
        assert_allclose(e, e.transpose(p), atol=1.e-12)
    # Analytic dependence on each input also moves the output frequency.
    h = 1.e-6
    x, y, i, j = hp.run(water, [(u+t, v) for t in (h, -h, 1j*h, -1j*h)]).beta
    assert_allclose((x-y)/(2*h), (i-j)/(2j*h), atol=1.e-7, rtol=0.)


def test_origin_axis_and_orbital_parity(water):
    q = Rotation.from_rotvec([.54, -.82, .91]).as_matrix()
    xyz = water.mol.atom_coords(unit='Angstrom') @ q.T
    other = radc_cvs.reference([(water.mol.atom_symbol(i), x) for i, x in enumerate(xyz)])
    params = dict(freq=(.0428, .0656), damping=.008, frozen=1)
    a = hp.run(water, **params)
    b = hp.run(other, origin=[1.2, -.9, -2.2], **params)
    expected = np.einsum('ia,jb,kc,nabc->nijk', q, q, q, a.beta)
    assert_allclose(b.beta, expected, atol=1.e-8, rtol=0.)
    assert_allclose(b.dipole, q @ a.dipole, atol=1.e-9, rtol=0.)
    assert_allclose(b.vector, a.vector @ q.T, atol=1.e-8, rtol=0.)
    assert_allclose(a.parallel, b.parallel, atol=1.e-8, rtol=0.)
    mf = copy(water)
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[:, ::2] *= -1.
    c = hp.run(mf, origin='mass', **params)
    assert_allclose(c.terms, a.terms, atol=1.e-12, rtol=0.)


def test_independent_fit_and_dense_response(water, monkeypatch):
    mf = scf.RHF(water.mol).density_fit(auxbasis=adc_df.JK).run(conv_tol=1.e-13)
    for fit in (False, True):
        levels = bench.tpa._columns(mf, (), 65, fit)
        expected = bench.explicit(*levels, .04, -.02, .01)
        r = hp.run(mf, (.04, -.02), damping=.01, auxbasis=adc_df.RI if fit else None)
        assert r.metadata['fitted'] is fit
        assert_allclose(r.terms[0], expected, atol=1.e-10, rtol=0.)

    def forbidden(*args, **kwargs):
        raise AssertionError('requested explicit ADC eigenvectors')

    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    assert hp.run(water).metadata['solves'] == (1,)


def test_inversion():
    mf, _ = bench.ap.molecule('h2')
    r = hp.run(mf, [(.041, .13), (.041, -.041)], damping=.01)
    assert_allclose(r.beta, 0., atol=1.e-10)
    with pytest.raises(ValueError, match='nonzero'):
        _ = r.parallel


def test_dressed_and_bare_poles(water):
    e = adc_ee.solve(water, 1).E[0]
    bare = 2.*(water.mo_energy[5]-water.mo_energy[4])
    for pair in [(e, 0.), (e/2, e/2), (-e/2, -e/2), (-bare, .01)]:
        with pytest.raises(ValueError, match='move the threshold'):
            hp.run(water, pair)
        assert np.isfinite(hp.run(water, pair, damping=.008).beta).all()


@pytest.mark.parametrize('freq', [True, 'static', [], [None, 0], [0.], [.1, .2, .3],
                                  [[.1], [.2]], [np.nan, .02], [np.inf, .02]])
def test_invalid_frequency(water, freq):
    with pytest.raises(ValueError, match='frequencies'):
        hp.run(water, freq)


@pytest.mark.parametrize('options', [dict(damping=True), dict(damping=-.01), dict(damping=.01j),
                                    dict(freq=(.5j, .3), damping=.01), dict(damping=np.nan),
                                    dict(batch_size=False), dict(block_size=0), dict(gpu='cpu')])
def test_invalid_options(water, options):
    with pytest.raises((ValueError, TypeError)):
        hp.run(water, **options)


def test_memory_and_reference(water):
    with pytest.raises(MemoryError, match='workspace'):
        hp.run(water, max_memory=.01)
    with pytest.raises(TypeError, match='RHF'):
        hp.run(water.to_uhf())
