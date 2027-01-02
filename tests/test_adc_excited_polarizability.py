"""Initial excited multiplets, signed dispersion and complete ISR propagation."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from benchmarks import adc_excited_polarizability as bench, adc_polarizability as ap
from electrolites import adc_ee, adc_excited_polarizability as ep


@pytest.fixture(scope='module')
def water():
    return adc_ee.solve(ap.molecule('water')[0], 5)


@pytest.mark.parametrize('name', bench.tpa.CASES)
@pytest.mark.parametrize('fit', [False, True])
def test_determinants_and_fields(name, fit):
    row = bench.determinants(name, fit)
    assert max(row['tensor'], row['individual'], row['stark']) < 1.e-8
    assert max(row['residual'], row['overlap']) < 1.e-10


def test_author_and_window(water):
    z = .1+.001j
    a = adc_ee.solve(water._scf, 1)
    r = ep.analyze(a, freq=[0., z, -z.conjugate(), .1j, z])
    assert r.tensor.shape == (5, 1, 3, 3)
    assert r.backend == 'cpu' and r.metadata['dimension'] == 65
    assert r.metadata['rank_check']['complete']
    assert_allclose(r.isotropic[:2, 0], [7.76538009, 133.67312722+63.8213139j], atol=1.e-7)
    assert_allclose(r.tensor[1, 0, 0, 2], -186.877947-90.1785002j, atol=1.e-6)
    assert_allclose(r.tensor[1], r.tensor[2].conj(), atol=1.e-12)
    assert_allclose(r.tensor[1], r.tensor[4], atol=0., rtol=0.)
    assert_allclose(r.tensor[3].imag, 0., atol=1.e-12)
    assert_allclose(r.tensor, r.tensor.swapaxes(2, 3), atol=1.e-12)
    assert_allclose(r.tensor, ep.analyze(water, [0], freq=r.freq).tensor, atol=1.e-10)
    assert np.max(abs(r.tensor-r.positive-r.negative)) > .04


def test_dark_intermediate_outside_parent(water, monkeypatch):
    # The projected operator must reject a pole even with zero residue
    # and when the parent has no saved eigenvector at that energy.
    short = adc_ee.solve(water._scf, 1)
    monkeypatch.setattr(ep._adc_ee_dipole.Operator, 'apply',
                        lambda op, x: np.zeros((len(x), 3, x.shape[1])))
    gap = water.E[2]-short.E[0]
    with pytest.raises(ValueError, match='projected ADC pole'):
        ep.analyze(short, freq=gap)
    damped = ep.analyze(short, freq=gap+.001j)
    assert np.max(abs(damped.positive)+abs(damped.negative)) == 0.


def test_multiplet_metric():
    mf = ap.molecule('lih')[0]
    a = adc_ee.solve(mf, 2)
    kwargs = dict(freq=[0., .075+.003j, .1j])
    r = ep.analyze(a, **kwargs)
    assert r.groups == ((0,), (1, 2)) and r.tensor.shape == (3, 2, 3, 3)
    u = copy(a)
    u._adc_es = copy(a._adc_es)
    u.U = u._adc_es.U = a.U.copy()
    u.U[:, 0] *= -1.
    # The second case uses normalized, independent but nonorthogonal
    # partner vectors. The spatial Gram matrix restores their subspace.
    for rotation in (np.array([[.6, .8], [-.8, .6]]), np.array([[1., .6], [0., .8]])):
        u.U[:, 1:] = a.U[:, 1:] @ rotation
        t = ep.analyze(u, [2, 1, 0], **kwargs)
        assert t.groups == ((1, 2), (0,))
        for key in ('positive', 'negative', 'ground', 'tensor'):
            assert_allclose(getattr(t, key), getattr(r, key)[:, ::-1], atol=1.e-10)
    with pytest.raises(ValueError, match='all degenerate'):
        ep.analyze(a, [2])
    with pytest.raises(ValueError, match='incomplete final-state'):
        ep.analyze(adc_ee.solve(mf, 2, verify_count=False))
    u.U[:, 1] = u.U[:, 2]
    with pytest.raises(ValueError, match='linearly dependent'):
        ep.analyze(u)


def test_downward_transition_and_poles():
    a = adc_ee.solve(ap.molecule('h2')[0], 2)
    static = ep.analyze(a, freq=0.)
    # Only the axial oscillator is bright. With f=2 E |mu|^2 / 3,
    # the static return to the ground state contributes -3 f / E^2.
    assert_allclose(static.ground[0, :, 2, 2], -3.*a.P/a.E**2, atol=1.e-13)
    gap = a.E[1]-a.E[0]
    for root, pole in [(0, gap), (1, gap), (0, -gap)]:
        with pytest.raises(ValueError, match='projected ADC pole'):
            ep.analyze(a, [root], freq=pole)
    for root in (0, 1):
        with pytest.raises(ValueError, match='ground-state pole'):
            ep.analyze(a, [root], freq=a.E[root])
    r = ep.analyze(a, freq=[gap+.001j, a.E[0]+.001j])
    assert r.cross_section()[0, 0] > 1. and r.cross_section()[0, 1] < -1.
    assert r.cross_section()[1, 0] < -1.
    assert np.max(abs(r.ground[:, 1])) < 1.e-20
    p = np.array([1., 0., 1j])/np.sqrt(2.)
    target = 4.*np.pi*nist.ALPHA*r.freq.real[:, None]*(p.conj() @ r.tensor @ p).imag
    assert_allclose(r.cross_section(p), target)
    assert_allclose(r.cross_section(), (2./3.)*target, atol=1.e-10)
    assert_allclose(r.stark(.2, p), -.01*(p.conj() @ r.tensor @ p).real)


def test_retained_doubles_and_full_border(water, monkeypatch):
    a = adc_ee.solve(water._scf, 65)
    indices = [12, 19, 31, 46, 48, 49, 53]
    r = ep.analyze(a, indices, freq=[0., .057+.001j], block_size=1)
    assert r.retained_doubles[0, :, 0].sum() == 12
    assert np.all(r.retained_doubles[0] > 0) and np.all(r.retained_doubles[1] == 0)
    monkeypatch.setattr(ep.mcd, '_KEEP_GAP', np.inf)
    u = ep.analyze(a, indices, freq=r.freq)
    assert (u.retained_doubles == 55).all()
    assert_allclose(r.tensor, u.tensor, rtol=1.e-9, atol=1.e-9)
    with pytest.raises(MemoryError, match='retained doubles'):
        ep.analyze(a, indices, freq=r.freq, block_size=1, max_memory=r.metadata['workspace_mb']+.01)


def test_rotation_origin_orbital_signs(water):
    rot = Rotation.from_rotvec([.4, -.55, .27]).as_matrix()
    xyz = water.mol.atom_coords(unit='Angstrom') @ rot.T
    mf = bench.radc_cvs.reference([(water.mol.atom_symbol(i), x) for i, x in enumerate(xyz)])
    mf.mo_coeff[:, ::2] *= -1.
    opts = dict(indices=[1, 0], freq=[0., .081+.004j])
    u = ep.analyze(adc_ee.solve(mf, 2), origin=[.3, -.5, .7], **opts)
    r = ep.analyze(water, **opts)
    assert_allclose(rot @ r.tensor @ rot.T, u.tensor, rtol=2.e-7, atol=2.e-7)


def test_stale_roots_and_budget(water):
    a = copy(water)
    a._adc_es = copy(a._adc_es)
    a.U = a._adc_es.U = water.U[:, [1, 0, 2, 3, 4]]
    with pytest.raises(ValueError, match='final-state residual'):
        ep.analyze(a)
    with pytest.raises(MemoryError, match='workspace'):
        ep.analyze(water, max_memory=.00001)


@pytest.mark.parametrize('kwargs', [dict(freq=[.1, -.1j]), dict(freq=[]), dict(freq=True),
                                    dict(freq=np.inf), dict(freq=[[.1]]), dict(indices=[]),
                                    dict(indices=[1, 1]), dict(indices=[-1]), dict(block_size=0),
                                    dict(batch_size=True), dict(degeneracy_tol=1.e-10),
                                    dict(origin=[0., np.nan, 1.]), dict(max_memory=-1.)])
def test_invalid(water, kwargs):
    with pytest.raises(ValueError):
        ep.analyze(water, **kwargs)


def test_field_validation(water):
    r = ep.analyze(water, [0], freq=[0., 1.e-7])
    assert_allclose(r.stark(.02)[0], 2.*r.stark(.02)[1], rtol=1.e-10)
    for p in ([0., 0., 1j], [0., 0., 2.], [0., np.nan, 0.], [.4]):
        with pytest.raises(ValueError, match='polarization'):
            r.stark(.1, p)
    for field in (True, -.1, [1.], np.inf):
        with pytest.raises(ValueError, match='field'):
            r.stark(field)
    with pytest.raises(ValueError, match='damping'):
        r.cross_section()
    with pytest.raises(ValueError, match='driving'):
        ep.analyze(water, [0], freq=.1j).stark(.1)
