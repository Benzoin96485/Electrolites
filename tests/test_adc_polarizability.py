"""Full linear response with two time orderings and no intermediate root list."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from pyscf.data.nist import ALPHA
from scipy.spatial.transform import Rotation

from benchmarks import adc_df, adc_polarizability as bench, radc_cvs
from electrolites import adc_ee, adc_polarizability as ap


@pytest.fixture(scope='module')
def water():
    return bench.molecule('water')[0]


@pytest.mark.parametrize('name', ['water', 'lih', 'h2', 'frozen'])
@pytest.mark.parametrize('fit', [False, True])
def test_explicit_sums(name, fit):
    r = bench.determinants(name, fit)
    assert r['residual'] < 1.e-10


@pytest.mark.parametrize('first,second', [('water', None), ('water', 'lih'), ('frozen', 'h2')])
@pytest.mark.parametrize('fit', [False, True])
def test_c6_pair_sum(first, second, fit):
    r = bench.dispersion(first, second, fit)
    assert r['err48'] < r['err12']


def test_published_ground_tensor():
    row = bench.table()
    assert row['dimension'] == 101024 and row['singles'] == 448


def test_cross_sections(water):
    z = np.array([.13+.001j, .48+.001j, .59+.001j, .61+.001j])
    r = ap.run(water, z)
    assert r.backend == 'cpu' and r.tensor.shape == (4, 3, 3)
    assert np.all(np.linalg.eigvalsh(r.tensor.imag) >= -1.e-11)
    assert_allclose(r.tensor, r.positive + r.negative)
    assert_allclose(r.cross_section(), np.mean([r.cross_section(p) for p in np.eye(3)], axis=0))
    left = np.array([1, 0, 1j])/np.sqrt(2.)
    assert_allclose(r.cross_section(left), r.cross_section(left.conj()))
    assert_allclose(r.cross_section(left), 2*np.pi*ALPHA*z.real*
                    (r.tensor[:, 0, 0]+r.tensor[:, 2, 2]).imag)
    for p in ([0, 0], [0, 0, 0], [True, False, False], [1., np.nan, 0.]):
        with pytest.raises(ValueError, match='unit polarization'):
            r.cross_section(p)
    for freq in (0., .2, -.2+.01j):
        with pytest.raises(ValueError, match='positive damping'):
            ap.run(water, freq).cross_section()


def test_scalar_grid_and_time_reversal(water):
    x = .0428+.009j
    z = np.array([x, .25j, -x.conjugate(), x, 0., .0428, -.0428, 0.])
    r = ap.run(water, z, batch_size=1, block_size=1)
    assert_allclose(r.tensor, ap.run(water, z, batch_size=9, block_size=32).tensor, atol=2.e-13)
    assert_allclose(r.tensor[0], r.tensor[2].conj())
    assert_allclose(r.tensor[0], r.tensor[3])
    assert_allclose(r.tensor[5], r.tensor[6])
    assert_allclose(r.tensor[4], ap.run(water).tensor[0])
    assert_allclose(r.tensor[[1, 4, 5, 6, 7]].imag, 0., atol=1.e-13)
    assert_allclose(r.tensor, r.tensor.transpose(0, 2, 1), atol=1.e-12)
    assert np.all(r.isotropic[[1, 4]].real > 0.)
    assert r.isotropic[1].real < r.isotropic[4].real


def test_origin_axes_and_mo_signs(water):
    rotation = Rotation.from_rotvec([.9, .34, -.7]).as_matrix()
    coords = water.mol.atom_coords(unit='Angstrom') @ rotation.T
    mf = radc_cvs.reference([(water.mol.atom_symbol(i), x) for i, x in enumerate(coords)])
    z = np.array([.05+.02j, .062, .37j])
    ref = ap.run(water, z, origin='mass')
    rotated = ap.run(mf, z, origin=[2., 1., -3.])
    assert_allclose(rotated.tensor, rotation @ ref.tensor @ rotation.T, atol=2.e-9, rtol=0.)
    mf = copy(water)
    mf.mo_coeff = mf.mo_coeff.copy()
    mf.mo_coeff[:, ::2] *= -1.
    assert_allclose(ap.run(mf, z).tensor, ref.tensor, atol=2.e-12)


def test_mixed_fit_and_outcore():
    mf, _ = bench.molecule('water')
    z = [.7j, .041]
    ref = ap.run(mf, z)
    mf._eri = None
    assert_allclose(ap.run(mf, z).tensor, ref.tensor, atol=2.e-12)
    mf = scf.RHF(mf.mol).density_fit(auxbasis=adc_df.JK).run(conv_tol=1.e-13)
    for fit in (False, True):
        r = ap.run(mf, z, auxbasis=adc_df.RI if fit else None)
        assert r.metadata['fitted'] is fit
        a, b = bench.sos(bench.determinant_states(mf, (), fit), z)
        assert_allclose(r.tensor, a+b, atol=2.e-10, rtol=0.)


def test_noninteracting_limit_and_pair_tensor():
    mol = gto.M(atom=bench.H2, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    mf._eri = np.zeros_like(mol.intor('int2e', aosym='s8'))
    mf.kernel()
    gap = mf.mo_energy[1]-mf.mo_energy[0]
    dip = mf.mo_coeff[:, 0] @ mol.intor_symmetric('int1e_r') @ mf.mo_coeff[:, 1]
    z = np.array([0., .1j, gap+.009j])
    expected = 4*gap*np.outer(dip, dip)/(gap**2-z**2)[:, None, None]
    assert_allclose(ap.run(mf, z).tensor, expected, atol=2.e-10)
    assert_allclose(ap.c6(mf, npoints=48).coefficient, 4*(dip @ dip)**2/(3*gap), atol=2.e-10)


def test_dressed_and_bare_pole_rejection(water):
    w = adc_ee.solve(water, 1).E[0]
    eps = water.mo_energy
    d = 2*(eps[5]-eps[4])
    for freq in [w, -w, d, -d, w+1.e-13j]:
        with pytest.raises(ValueError, match='move the threshold'):
            ap.run(water, freq)
    assert np.isfinite(ap.run(water, [w+.002j, d+.002j]).tensor).all()


def test_solve_without_eigenpairs(water, monkeypatch):
    def forbidden(*args, **kw):
        raise AssertionError('unexpected intermediate state calculation')

    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    monkeypatch.setattr(adc_ee._RADC, 'kernel', forbidden)
    monkeypatch.setattr(ap.radc_ee.RADCEE, 'get_trans_moments', forbidden)
    assert ap.run(water, 0.).isotropic[0].real > 2.


def test_unstable_reference_and_invalid_shifted_action(water, monkeypatch):
    def negative(*args):
        return dict(count=np.ones(len(args[3])))

    monkeypatch.setattr(ap.radc_count, '_inertia', negative)
    with pytest.raises(ValueError, match='positive singlet'):
        ap.run(water, .15j)
    monkeypatch.undo()
    monkeypatch.setattr(np.linalg, 'solve', lambda a, b: np.zeros_like(b))
    with pytest.raises(ArithmeticError, match='inaccurate'):
        ap.run(water)


def test_quadrature_symmetry(water):
    mf, _ = bench.molecule('lih')
    ab = ap.c6(water, mf, frozen=(0,), scale=.7, npoints=32)
    ba = ap.c6(mf, water, partner_frozen=(0,), scale=.7, npoints=32)
    assert ab.first.metadata['frozen'] == ba.second.metadata['frozen'] == (0,)
    assert ab.first is not ab.second
    assert_allclose(ab.coefficient, ba.coefficient, atol=1.e-13)
    assert_allclose(ab.first.freq, 1j*ab.omega)
    assert_allclose(ab.coefficient,
                    3/np.pi*ab.weights @ (ab.first.isotropic*ab.second.isotropic))
    assert np.all(ab.weights > 0.) and np.all(np.diff(ab.omega) > 0.)


@pytest.mark.parametrize('bad', [None, True, 'static', [], [np.nan], [np.inf], [[.2]], -.3j])
def test_frequency_validation(water, bad):
    with pytest.raises(ValueError, match='frequencies'):
        ap.run(water, bad)


@pytest.mark.parametrize('options', [
    dict(frozen=True), dict(frozen=5), dict(frozen=[1, 1]), dict(auxbasis=''),
    dict(gpu='no'), dict(block_size=True), dict(batch_size=.2), dict(max_memory=-3.),
    dict(origin=[0., 1., np.nan])])
def test_solver_validation(water, options):
    with pytest.raises((ValueError, TypeError)):
        ap.run(water, **options)


def test_memory_and_references(water):
    with pytest.raises(MemoryError, match='workspace'):
        ap.run(water, max_memory=.001)
    with pytest.raises(MemoryError, match='workspace'):
        ap.run(water, np.zeros(1000), max_memory=1.)
    with pytest.raises(MemoryError, match='quadrature'):
        ap.c6(water, npoints=10000, max_memory=1.)
    for opts in [dict(npoints=0), dict(scale=-1.), dict(partner_frozen=1)]:
        with pytest.raises(ValueError):
            ap.c6(water, **opts)
    with pytest.raises(TypeError, match='RHF'):
        ap.run(water.to_uhf())
    mf = copy(water)
    mf.converged = False
    with pytest.raises(RuntimeError):
        ap.run(mf)
    mf = radc_cvs.reference(bench.LIH)
    with pytest.raises(ValueError, match='degenerate'):
        ap.run(mf, frozen=(3,))
