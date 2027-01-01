"""Electric-dipole absorption by two incoming fields, summed over complete groups."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from scipy.spatial.transform import Rotation

from benchmarks import adc_df, adc_polarizability as ap, adc_two_photon as bench, radc_cvs
from electrolites import adc_ee, adc_two_photon as tp

X, Y, Z = np.eye(3)
L = (X+1j*Y)/np.sqrt(2.)
R = L.conj()


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=ap.WATER, unit='Bohr', basis='sto3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-9)
    return adc_ee.solve(mf, 5)


@pytest.fixture(scope='module')
def lithium():
    return adc_ee.solve(ap.molecule('lih')[0], 2)


@pytest.mark.parametrize('name', bench.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_explicit_determinants(name, fit):
    row = bench.determinants(name, fit)
    assert row['tensor'] < 1.e-9
    assert row['relative_gram'] < 1.e-10


def test_published_water_archive(water):
    # Evaluated with the authors' SOS routine and full 65-state archive.
    r = tp.analyze(water)
    assert r.backend == 'cpu'
    assert r.metadata['dimension'] == 65 and r.metadata['shifts'] == 5
    assert r.metadata['rank_check']['complete']
    assert r.first.shape == r.second.shape == (5, 3, 3)
    assert_allclose(r.tensor.imag, 0.)
    assert_allclose(r.first.transpose(0, 2, 1), r.second)
    assert_allclose(r.photons.sum(axis=1), water.E)
    assert_allclose(r.parallel, [.00272456103647, .045061468595, 2.79812363570,
                                 .984704608900, 1.33343990474], atol=2.e-9, rtol=0.)
    norm = (abs(r.tensor)**2).sum(axis=(1, 2))
    tr = abs(r.tensor.trace(axis1=1, axis2=2))**2
    assert_allclose(r.parallel, (tr+2*norm)/15.)
    assert_allclose(r.perpendicular, (3*norm-tr)/30.)


def test_permutation_and_origin(water):
    a = tp.analyze(water, [4, 0, 3], fraction=.31, damping=.021, batch_size=1, block_size=1)
    b = tp.analyze(water, [4, 0, 3], fraction=.69, damping=.021, origin=[1.2, -.1, 5.7])
    assert a.groups == ((4,), (0,), (3,))
    assert a.metadata['shifts'] == 6
    assert_allclose(a.energy, water.E[[4, 0, 3]])
    assert_allclose(a.photons, b.photons[:, ::-1])
    assert_allclose(a.first, b.second.swapaxes(1, 2), atol=1.e-12)
    assert_allclose(a.second, b.first.swapaxes(1, 2), atol=1.e-12)
    assert np.linalg.norm(a.tensor.imag) > .1
    assert np.linalg.norm(a.tensor-a.tensor.swapaxes(1, 2)) > .1
    assert_allclose(a.strength((L, Z)), b.strength((Z, L)), atol=1.e-12)


def test_independent_of_final_window(monkeypatch, water):
    short = adc_ee.solve(water._scf, 1)

    def forbidden(*args, **kw):
        raise AssertionError('an intermediate eigenstate list was requested')

    monkeypatch.setattr(adc_ee, 'solve', forbidden)
    a, b = tp.analyze(short), tp.analyze(water, [0])
    assert a.metadata['dimension'] == 65 and len(short.E) == len(a.energy) == 1
    assert_allclose(a.parallel, b.parallel, atol=1.e-13)
    assert min(abs(a.tensor-b.tensor).max(), abs(a.tensor+b.tensor).max()) < 1.e-11


def _so3(p, q, matrix):
    """Direct Euler-angle integration, independent of coupled Cartesian weights."""
    phi = 2*np.pi*np.arange(9)/9
    x, w = np.polynomial.legendre.leggauss(5)
    a, b, c = np.meshgrid(phi, np.arccos(x), phi, indexing='ij')
    angles = np.stack([a, b, c], axis=-1).reshape(-1, 3)
    u = Rotation.from_euler('ZYZ', angles).as_matrix()
    values = np.einsum('ri,fij,rj->fr', u @ p, matrix, u @ q)
    values = (abs(values)**2).reshape(len(matrix), 9, len(x), 9)
    return values.mean(axis=(1, 3)) @ (w/2.)


@pytest.mark.parametrize('p,q', [(X, X), (X, Y), (L, L), (L, R), (L, Z),
                                   ((X+2j*Y-Z)/np.sqrt(6.), (Z+Y+1j*X)/np.sqrt(3.))])
def test_so3_and_fixed_absorption(water, p, q):
    r = tp.analyze(water, fraction=.26, damping=.009)
    powder = r.strength((p, q))
    fixed = r.strength((p, q), orientational_average=False)
    assert_allclose(powder, _so3(p, q, r.tensor), atol=2.e-13)
    assert_allclose(fixed, abs(np.einsum('a,fab,b->f', p, r.tensor, q))**2, atol=1.e-13)
    assert_allclose(powder, r.strength((np.exp(.3j)*p, np.exp(-.7j)*q)), atol=1.e-13)
    if np.array_equal(p, L) and np.array_equal(q, L):
        assert np.linalg.norm(powder-r.strength((L, R))) > .1
        assert np.linalg.norm(fixed-abs(p.conj() @ r.tensor @ q)**2) > .1


def test_degenerate_final_rotation(lithium):
    assert len(lithium.E) == 3
    kwargs = dict(fraction=.31, damping=.023)
    r = tp.analyze(lithium, **kwargs)
    assert r.groups == ((0,), (1, 2))
    assert r.parallel.shape == (2,) and r.tensor.shape == (3, 3, 3)
    assert_allclose(r.photons[1], r.photons[2])
    assert_allclose(r.parallel[1], _so3(X, X, r.tensor[1:]).sum())
    assert_allclose(r.strength((L, R))[1], _so3(L, R, r.tensor[1:]).sum())
    a = copy(lithium)
    a._adc_es = copy(lithium._adc_es)
    for q in (np.array([[.6, .8], [-.8, .6]]), np.array([[.6, .8], [.8, .6]])):
        a.U = a._adc_es.U = lithium.U.copy()
        a.U[:, 0] *= -1.
        a.U[:, 1:] = lithium.U[:, 1:] @ q
        t = tp.analyze(a, **kwargs)
        assert_allclose(t.tensor[0], -r.tensor[0], atol=1.e-11)
        assert_allclose(t.parallel, r.parallel, atol=1.e-10, rtol=1.e-12)
        assert_allclose(t.strength((L, R)), r.strength((L, R)), atol=1.e-10)
        assert_allclose(t.strength((X, Z), orientational_average=False),
                        r.strength((X, Z), orientational_average=False), atol=1.e-10)


def test_missing_partner_and_dependency(lithium):
    with pytest.raises(ValueError, match='all degenerate'):
        tp.analyze(lithium, [1])
    short = adc_ee.solve(lithium._scf, 2, verify_count=False)
    with pytest.raises(ValueError, match='incomplete final-state'):
        tp.analyze(short)
    assert tp.analyze(short, [0]).metadata['rank_check']['complete']
    a = copy(lithium)
    a._adc_es = copy(lithium._adc_es)
    a.U = a._adc_es.U = lithium.U.copy()
    a.U[:, 1] = a.U[:, 2]
    with pytest.raises(ValueError, match='linearly dependent'):
        tp.analyze(a)


def test_stale_vector_without_stale_eigenvalue(water):
    a = copy(water)
    a._adc_es = copy(water._adc_es)
    a.U = a._adc_es.U = water.U[:, [1, 0, 2, 3, 4]]
    with pytest.raises(ValueError, match='final-state residual'):
        tp.analyze(a)


def test_inversion_and_true_intermediate_pole():
    mf, _ = ap.molecule('h2')
    a = adc_ee.solve(mf, 2)
    assert a.P[0] > .1 and a.P[1] < 1.e-20
    r = tp.analyze(a)
    assert r.parallel[0] < 1.e-22 and r.parallel[1] > 10.
    assert_allclose(r.first[1], r.second[1], atol=1.e-14)
    ratio = a.E[0]/a.E[1]
    with pytest.raises(ValueError, match='ADC root'):
        tp.analyze(a, [1], fraction=ratio)
    z = tp.analyze(a, [1], fraction=ratio, damping=.001)
    assert z.parallel[0] > 1.e4 and z.first[0, 2, 2].imag != 0.
    assert_allclose(z.first[0, 2, 2].real, 0., atol=1.e-7)


def test_rotation_and_mo_signs(water):
    rotation = Rotation.from_rotvec([.4, .6, -.27]).as_matrix()
    xyz = water.mol.atom_coords(unit='Angstrom') @ rotation.T
    mf = radc_cvs.reference([(water.mol.atom_symbol(i), x) for i, x in enumerate(xyz)])
    mf.mo_coeff[:, ::2] *= -1.
    opts = dict(fraction=.36, damping=.013)
    r = tp.analyze(water, **opts)
    t = tp.analyze(adc_ee.solve(mf, 5), **opts)
    assert bench._signed_error(rotation @ r.tensor @ rotation.T, t.tensor) < 1.e-6
    assert_allclose(r.parallel, t.parallel, atol=1.e-6)


def test_independent_fits(water):
    mf = scf.RHF(water.mol).density_fit(auxbasis=adc_df.JK).run(conv_tol=1.e-13)
    for fit in (False, True):
        adc = adc_ee.solve(mf, 3, auxbasis=adc_df.RI if fit else None)
        t = tp.analyze(adc)
        assert t.metadata['fitted'] is fit
        ref = bench._columns(mf, (), 3, fit)
        assert bench._distance(*bench.ordered(*ref, .5, 0.), t)[0] < 1.e-9


@pytest.mark.parametrize('bad', [
    dict(fraction=0.), dict(fraction=1.), dict(fraction=np.nan), dict(fraction=[.5]),
    dict(damping=False), dict(damping=-.1), dict(damping=np.inf), dict(damping=1j),
    dict(indices=[]), dict(indices=[-1]), dict(indices=[0, 0]), dict(indices=[False]),
    dict(degeneracy_tol=1.e-10), dict(block_size=-1), dict(batch_size=False),
    dict(origin=[0., np.inf, 0.]), dict(max_memory=-1.)
])
def test_validation(water, bad):
    with pytest.raises(ValueError):
        tp.analyze(water, **bad)


def test_model_and_memory(water):
    with pytest.raises(MemoryError, match='workspace'):
        tp.analyze(water, max_memory=.001)
    with pytest.raises(TypeError, match='restricted'):
        tp.analyze(adc_ee.solve(water._scf.to_uhf(), 2))
    with pytest.raises(NotImplementedError, match='valence'):
        tp.analyze(adc_ee.solve(water._scf, 2, ncvs=1))
    t = tp.analyze(water)
    with pytest.raises(ValueError, match='fixed orientation'):
        t.strength(orientational_average=False)
    with pytest.raises(TypeError, match='boolean'):
        t.strength(orientational_average='no')
    for p in ((X, 2*X), (X, [0., np.inf, 0.]), (X,), [1, 0, 0], (X, .5*L)):
        with pytest.raises(ValueError, match='unit polarizations'):
            t.strength(p)
