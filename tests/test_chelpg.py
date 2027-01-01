"""Independent point potentials, linear constraints and native CHELPG grids."""
from copy import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto

from benchmarks import chelpg_orca as native, chelpg_radii
from electrolites import chelpg
from electrolites._esp_grid import radii_of


@pytest.fixture(scope='module')
def water():
    return native.reference('water')


@pytest.fixture(scope='module')
def archive():
    data = json.loads(native.DATA.read_text())
    assert set(data) == {tag for tag, *_ in native.cases()}
    return data


@pytest.fixture(scope='module')
def states():
    return {}


def check_case(archive, states, tag, name, options, gpu=False):
    if name not in states:
        seed = archive[tag].get('dm0')
        states[name] = native.reference(name, gpu, dm0=None if seed is None else np.asarray(seed))
    mf = states[name]
    a = chelpg.kernel(mf, **options, return_grid=True)
    d = native.compare(a, archive[tag])
    assert d['grid'] < 5.1e-8 and d['esp'] < 1.e-8
    assert d['charges'] < (7.e-8 if options.get('dipole') else 1.e-8)
    assert a['backend'] == ('gpu' if gpu else 'cpu')
    assert a['constraint_error'] < 1.e-9
    assert abs(a['total_charge']-mf.mol.charge) < 1.e-12
    if options.get('dipole'):
        assert d['dipole'] < 1.e-9
    return a


@pytest.mark.parametrize('tag,name,opts', list(native.cases()))
def test_native(archive, states, tag, name, opts):
    check_case(archive, states, tag, name, opts)


def test_exclusion_table():
    data = json.loads(chelpg_radii.DATA.read_text())
    assert len(data) == 236
    chelpg_radii.verify(data)


def test_ecp_uses_original_element():
    mol = native.reference('hi').mol
    assert mol.atom_charges()[0] != 53
    assert_allclose(radii_of(mol, 'COSMO'), [2.32, 1.30])
    with pytest.raises(ValueError, match='BW'):
        chelpg.grid(mol, radii='bw')
    assert_allclose(chelpg.grid(mol), chelpg.grid(mol, radii=[2.32, 1.30]))


@pytest.mark.parametrize('system', ['water', 'nh2', 'fluoride', 'hi'])
def test_electrostatic_operator(system):
    mf = native.reference(system)
    m = mf.mol
    points = np.random.default_rng(718).normal(size=(14, 3))+2.3
    before = m._env.copy()
    dm = np.asarray(mf.make_rdm1()).reshape(-1, m.nao, m.nao).sum(0)
    expected = []
    for p in points:
        with m.with_rinv_origin(p):
            v = np.sum(m.atom_charges()/np.linalg.norm(m.atom_coords()-p, axis=1))
            expected.append(v-np.einsum('ij,ji', dm, m.intor_symmetric('int1e_rinv')))
    assert_allclose(chelpg.potential(mf, points, block_size=3), expected, atol=4.e-13, rtol=0)
    assert_allclose(m._env, before, rtol=0, atol=0)


def test_compact_and_unconstrained(water):
    # Independent dense KKT solve for one well-conditioned example.
    r = chelpg.kernel(water, block_size=113, return_grid=True)
    xyz = water.mol.atom_coords()
    inv = 1./np.linalg.norm(r['grid'][:, None]-xyz, axis=2)
    a = np.block([[inv.T @ inv, np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]])
    q = np.linalg.solve(a, np.r_[inv.T @ r['potential'], 0.])[:-1]
    residual = inv @ q-r['potential']
    assert_allclose(r['charges'], q, atol=1.e-12, rtol=0)
    assert_allclose(r['rms'], np.mean(residual**2)**.5, atol=1.e-15)
    assert_allclose(r['relative_error'], np.linalg.norm(residual)/np.linalg.norm(r['potential']))
    assert r['nfree'] == 2
    x = chelpg.kernel(water, block_size=127)
    assert 'grid' not in x and 'potential' not in x
    assert_allclose(x['charges'], r['charges'], atol=1.e-12, rtol=0)
    assert_allclose(chelpg.grid(water.mol, block_size=257), r['grid'], atol=0, rtol=0)


def test_site_constraints(water):
    base = chelpg.kernel(water)
    assert abs(base['charges'][1]-base['charges'][2]) > 5.e-4
    equal = chelpg.kernel(water, equivalent=[[1, 2], [2, 1]])
    assert equal['nfree'] == 1
    assert_allclose(equal['charges'][1], equal['charges'][2], atol=1.e-15)
    assert equal['rms'] > base['rms']
    fixed = chelpg.kernel(water, equivalent=[[1, 2]], fixed={0: -.8})
    assert fixed['nfree'] == 0
    assert_allclose(fixed['charges'], [-.8, .4, .4], atol=1.e-14)
    with pytest.raises(ValueError, match='inconsistent'):
        chelpg.kernel(water, dipole=True, fixed={1: 1.})
    with pytest.raises(ValueError, match='inconsistent'):
        chelpg.kernel(water, equivalent=[[0, 1]], fixed={0: .1, 1: .5})


@pytest.mark.parametrize('block', [1, 3, 11, 200])
@pytest.mark.parametrize('dim', [1, 2, 3])
def test_exact_recovery_and_translation(block, dim):
    rng = np.random.default_rng(92)
    a = rng.normal(size=(6, 3))
    a[:, dim:] = 0.
    p = rng.normal(size=(37, 3))+2.
    q = rng.normal(size=len(a))
    v = (1./np.linalg.norm(p[:, None]-a, axis=2)) @ q
    x = chelpg.fit(a, p, v, q.sum(), dipole=q @ a, block_size=block)
    assert x['nfree'] == len(q)-1-dim
    assert_allclose(x['charges'], q, atol=3.e-13)
    assert x['relative_error'] < 1.e-13
    shift = np.array([-12., 3., 14.])
    y = chelpg.fit(a+shift, p+shift, v, q.sum(), dipole=q @ a+q.sum()*shift,
                  block_size=block)
    assert_allclose(y['charges'], q, atol=1.e-12)
    assert_allclose(y['dipole'], x['dipole']+q.sum()*shift, atol=1.e-12)
    if dim < 3:
        with pytest.raises(ValueError, match='inconsistent'):
            chelpg.fit(a, p, v, q.sum(), dipole=q @ a+[0., 0., .02])


def test_rank_and_zero_potential():
    p = np.array([[0., 1., 0.], [0., 2., 1.]])
    a = np.array([[-1., 0., 0.], [1., 0., 0.]])
    with pytest.raises(ValueError, match='rank deficient'):
        chelpg.fit(a, p, np.zeros(2), 0.)
    r = chelpg.fit(a, p, np.zeros(2), 0., fixed={0: 0.})
    assert r['relative_error'] == 0. and r['rms'] == 0.
    assert chelpg.fit(a, p, [0., 0.], 1., equivalent=[[0, 1]])['relative_error'] == np.inf


@pytest.mark.parametrize('options', [
    dict(block_size=0), dict(block_size=True), dict(block_size=2.5),
    dict(spacing=0), dict(spacing=np.inf), dict(rmax=np.nan),
    dict(rmax=.01), dict(spacing=1.e-12), dict(spacing=100),
    dict(radii='bad'), dict(radii=[1., 2.]), dict(radii=[1., 2., np.inf]),
    dict(radii=[1., -1., 1.]), dict(radii=[True]*3),
])
def test_invalid_grid(water, options):
    with pytest.raises(ValueError):
        chelpg.grid(water.mol, **options)


def test_invalid_inputs(water):
    mf = copy(water)
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        chelpg.kernel(mf)
    assert chelpg.kernel(mf, dm=water.make_rdm1())['npoints'] == 3912
    with pytest.raises(ValueError, match='density trace'):
        chelpg.kernel(mf, dm=water.make_rdm1()*.5)
    with pytest.raises(ValueError, match='boolean'):
        chelpg.kernel(water, dipole=1)
    with pytest.raises(ValueError, match='coincides'):
        chelpg.potential(water, water.mol.atom_coords())
    with pytest.raises(NotImplementedError):
        chelpg.grid(gto.M(atom='He 0 0 0; ghost-He 1 0 0', verbose=0))
    with pytest.raises(ValueError, match='full-range'):
        with water.mol.with_range_coulomb(.2):
            chelpg.kernel(water)


@pytest.mark.parametrize('options', [
    dict(fixed=[1]), dict(fixed={-1: 1}), dict(fixed={0: np.nan}),
    dict(fixed={True: 1}), dict(equivalent=[[1]]), dict(equivalent=[[0, 0]]),
    dict(equivalent=[[1, 2]]), dict(dipole=1.), dict(dipole=[1., 2.]),
])
def test_invalid_fit(options):
    with pytest.raises(ValueError):
        chelpg.fit([[0, 0, 0], [0, 0, 1]], [[1, 2, 3]], [1.], 0., **options)
