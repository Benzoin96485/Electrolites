"""Real-space, operator, integral and invariance tests for Gaussian half-spaces."""
import json

import numpy as np
import pytest
from pyscf import gto, scf
from scipy.integrate import simpson
from scipy.special import ndtr

from electrolites import eda_displacement as cd
from electrolites import eda_nocv


def carbon(cart=False):
    mol = gto.M(atom='C .1 .5 -.2; He .3 -.2 1.6', basis='cc-pvtz',
                cart=cart, verbose=0, parse_arg=False)
    a = np.random.default_rng(712).normal(size=(3, mol.nao, mol.nao))
    return mol, .5*(a+a.transpose(0, 2, 1))


@pytest.mark.parametrize('cart', [True, False])
@pytest.mark.parametrize('axis', [(0., 0., 1.), (1., -.3, .2), (.7, 1., 0.)])
def test_whole_space_operators(cart, axis):
    m, dm = carbon(cart)
    origin = np.array([.2, .5, .3])
    r = cd.project(m, dm, [-80., 1., -1., 80.], axis=axis, origin=origin)
    s = m.intor_symmetric('int1e_ovlp')
    z = np.einsum('d,dij->ij', r.axis, m.intor_symmetric('int1e_r', comp=3))
    full = (dm*s).sum(axis=(1, 2))
    first = (dm*z).sum(axis=(1, 2)) - full*(origin @ r.axis)
    np.testing.assert_allclose(r.electrons, full, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(r.first_moment, first, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(r.charge[:, -1], full, atol=2.e-12, rtol=0.)
    np.testing.assert_array_equal(r.charge[:, 0], 0.)
    np.testing.assert_array_equal(r.density[:, [0, -1]], 0.)
    assert r[1].density.shape == (4,)


def test_normal_product():
    # Two distinct normalized s Gaussians, including the off-diagonal density.
    m = gto.M(atom='He .2 .3 .7; H -.1 .2 -.5', spin=1, unit='Bohr', verbose=0,
              basis={'He': [[0, [1.8, 1.]]], 'H': [[0, [.4, 1.]]]})
    dm = np.array([[0., .5], [.5, 0.]])
    a, b = m.atom_coords()
    p = (1.8*a+.4*b)/2.2
    z = np.linspace(-5, 5, 259)
    r = cd.project(m, dm, z, axis=[1., 2., 3.], block_size=1)
    s = m.intor_symmetric('int1e_ovlp')[0, 1]
    u = (z-p @ r.axis)*np.sqrt(4.4)
    np.testing.assert_allclose(r.charge, s*ndtr(u), atol=3.e-14, rtol=0.)
    np.testing.assert_allclose(r.density, s*np.sqrt(2.2/np.pi)*np.exp(-u*u/2),
                               atol=3.e-14, rtol=0.)


@pytest.mark.parametrize('cart', [True, False])
def test_oblique_plane_quadrature(cart):
    # Integrate AO values in a tilted plane with independent Gauss-Legendre
    # nodes in each direction. Include f and g angular products.
    m = gto.M(atom='H .1 .2 -.1; H -.2 .1 .3', unit='Bohr', cart=cart, verbose=0,
              basis=[[0, [.62, .7], [.28, .4]], [1, [.53, 1.]], [2, [.48, 1.]],
                     [3, [.61, 1.]], [4, [.74, 1.]]])
    d = np.random.default_rng(42).normal(size=(m.nao, m.nao))
    d = .5*(d+d.T)
    first, second = np.array([.6, .8, 0.]), np.array([-.64, .48, .6])
    normal = np.cross(first, second)
    origin = np.array([.04, .4, .6])
    z = np.array([-.49, .32, 1.])
    a = cd.project(m, d, z, axis=normal, origin=origin)
    x, w = np.polynomial.legendre.leggauss(100)
    grid = (x[:, None, None]*first + x[None, :, None]*second)*11.
    vals = []
    for u in z:
        pts = (grid+origin+u*normal).reshape(-1, 3)
        ao = m.eval_gto('GTOval_cart' if cart else 'GTOval_sph', pts)
        vals.append(121.*(w @ np.einsum('pi,pi->p', ao@d, ao).reshape(len(w), -1) @ w))
    np.testing.assert_allclose(a.density, vals, atol=3.e-11, rtol=0.)
    h = .0003
    values = cd.project(m, d, np.concatenate([z+i*h for i in (-2, -1, 1, 2)]),
                        axis=normal, origin=origin).charge.reshape(4, len(z))
    np.testing.assert_allclose(a.density, np.array([1, -8, 8, -1]) @ values / (12*h),
                               atol=2.e-9, rtol=0.)


def test_moment_and_reversal():
    m, dm = carbon()
    dm = dm[:2, None]
    axis = np.array([-.21, .5, -.1])
    z = np.linspace(-15., 15., 601)
    a = cd.project(m, dm, z, axis=axis)
    b = cd.project(m, dm, -z+.31, axis=-axis, origin=.31*a.axis, block_size=37)
    np.testing.assert_allclose(b.density, a.density, atol=3.e-12, rtol=0.)
    np.testing.assert_allclose(b.charge+a.charge, np.broadcast_to(a.electrons[..., None],
                               a.charge.shape), atol=3.e-12, rtol=0.)
    assert a.charge.shape == (2, 1, 601)


@pytest.fixture(scope='module')
def h4():
    from benchmarks.eda_displacement_orca import calculate
    return calculate('hh')


def test_stages_and_density_moment(h4):
    z = np.linspace(-14., 14., 701)
    curve = cd.analyze(h4, z, max_groups=1)
    assert len(curve.groups) == 1 and curve.correlation is None
    a = curve.total
    np.testing.assert_allclose(a.charge, curve.pauli.charge+curve.orbital.charge, atol=1.e-14)
    np.testing.assert_allclose(curve.orbital.charge,
                               curve.groups[0][1].charge+curve.unresolved.charge, atol=1.e-14)
    # Integration by parts for a neutral deformation with vanishing tails.
    assert abs(a.electrons) < 1.e-12
    assert abs(simpson(a.charge, x=z)+a.first_moment) < 1.e-9
    assert abs(simpson(z*a.density, x=z)-a.first_moment) < 1.e-9
    assert abs(a.first_moment) > 1.e-4
    with pytest.raises(ValueError, match='channel'):
        cd.analyze(h4, z, channel='alpha')
    with pytest.raises(ValueError, match='max_groups'):
        cd.analyze(h4, z, max_groups=-2)


def test_unrestricted():
    from benchmarks.eda_displacement_orca import calculate
    result = calculate('nh')
    z = np.array([2., 3., 4.])
    a, b, both = [cd.analyze(result, z, channel=s) for s in ('alpha', 'beta', 'total')]
    for k in ('pauli', 'orbital', 'unresolved', 'total'):
        np.testing.assert_allclose(getattr(a, k).charge+getattr(b, k).charge,
                                   getattr(both, k).charge, atol=1.e-12)
    assert len(a.groups)+len(b.groups) == len(both.groups)
    assert abs(a.total.charge-b.total.charge).max() > 1.e-5


def test_double_hybrid():
    from test_eda_dh import AUX, SYSTEMS, reference
    _, frags, spins = SYSTEMS['hh']
    r = eda_nocv.eda(reference('hh'), frags, spins=spins, double_hybrid='B2PLYP',
                     mp2_density='unrelaxed', ri_auxbasis=AUX)
    prof = cd.analyze(r, [-1., 0., 1.], max_groups=0)
    assert prof.groups == () and abs(prof.correlation.density).max() > 1.e-8
    np.testing.assert_allclose(prof.total.density, prof.pauli.density+prof.orbital.density
                               + prof.correlation.density, atol=1.e-12)


@pytest.mark.parametrize('cp', [False, True])
def test_boundary(cp):
    mol = gto.M(atom='He 0 0 -1.5; He 0 0 1.5', unit='Bohr', basis='6-31g', verbose=0)
    r = eda_nocv.eda(scf.RHF(mol).run(), [[0], [1]], counterpoise=cp)
    (a, density), = cd.boundaries(r, [0, 1])
    (b, density2), = cd.boundaries(r, [1, 0], samples=60)
    assert abs(a-1.5) < 1.e-10 and abs(a+b-3) < 1.e-10
    assert abs(density-density2) < 1.e-11 and density > 0.
    assert cd.boundaries(r, [0, 1], density_min=2*density) == []
    assert abs(cd.analyze(r, [0.]).total.charge[0]) < 1.e-11
    with pytest.raises(ValueError, match='different fragments'):
        cd.boundaries(r, [0, 0])


def test_invalid(h4):
    dm = h4['dm_adduct']
    mol = h4['mol']
    for d in (np.eye(3), np.full_like(dm, np.inf), np.tri(mol.nao)):
        with pytest.raises(ValueError):
            cd.project(mol, d, [0.])
    for options in (dict(axis=[0., 0., 0.]), dict(axis=[0., 2.]), dict(block_size=0),
                    dict(origin=[1, 2, np.inf]), dict(block_size=True)):
        with pytest.raises(ValueError):
            cd.project(mol, dm, [0.], **options)
    for bad in ('1e-8', -1., np.nan, 0.j, True):
        with pytest.raises(ValueError, match='density_min'):
            cd.boundaries(h4, [0, 2], density_min=bad)
    for bad in (0, True, np.array(1), [-1, 2], [0, 1, 2], (3, False)):
        with pytest.raises(ValueError, match='indices'):
            cd.boundaries(h4, bad)
    with pytest.raises(ValueError, match='distances'):
        cd.project(mol, dm, [])


def test_grid_archive():
    from benchmarks.eda_displacement_orca import ARCHIVE, check, compare
    data = json.loads(ARCHIVE.read_text())
    check(data)
    rows = data['cases']
    assert sum(len(v['profiles']) for v in rows.values()) == 60
    for key in ('hh', 'nh'):
        values = list(compare(key, rows[key]))
        for a in values[1::2]:
            assert abs(a['electrons']) < 1.e-11
            assert abs(a['slab']) < 1.e-8
            assert a['plane'] < 1.e-8
    rows['nh']['profiles'][0]['pair'] += 1
    with pytest.raises(ValueError, match='labels'):
        check(data)


def test_metal_crossings_and_subspace():
    from benchmarks.eda_displacement_orca import calculate
    # The gold pseudopotential produces an additional near-core root.
    res = calculate('au-HF')
    left, right = cd.boundaries(res, (0, 1), samples=257)
    assert .19 < left[0] < .22 and 1.99 < right[0] < 2.01
    assert 0. < left[1] < .002 < right[1]
    r = cd.analyze(res, [left[0], right[0]], max_groups=3, degeneracy_tol=1.e-5)
    np.testing.assert_allclose(r.total.charge, [-.002433169, .107520923], atol=5.e-7, rtol=0.)
    assert [g.indices for g, _ in r.groups] == [(0,), (1, 2), (3,)]
    assert r.groups[1][1].charge[1] < 0. < r.groups[0][1].charge[1]
    np.testing.assert_allclose(r.orbital.charge, r.unresolved.charge
                               + sum(p.charge for _, p in r.groups), atol=1.e-13)
