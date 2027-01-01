"""Original-frame valence densities, independent quadrature and cube checks."""

import numpy as np
from pyscf import dft
import pytest

from benchmarks import gfn_fod_grid_orca as ref
from test_gfn import gfn, require_data, system


def verify_frame(gfn, device):
    # Leave the input molecule in an unrelated AO basis and translate it
    # away from the center used internally in the multipole integrals.
    shift = np.array([2.4, -1.2, 3.7])
    mol = system('water', translation=shift)
    mf = gfn(mol, 1, device=device, temperature=12000.).run()
    assert mol.nao != mf.basis.nao
    xyz = np.random.default_rng(731).normal(size=(141, 3))+shift
    ao = mf.basis.mol.eval_gto('GTOval_sph', xyz-mf.basis.center)
    for field, dm in [('density', mf.make_rdm1()), ('fod', mf.fod())]:
        expected = np.einsum('ij,jk,ik->i', ao, dm, ao)
        actual = mf.density_grid(xyz, field, block_size=41)
        np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=2.e-12)
        assert actual.min() >= -1.e-14
        other = gfn(system('water'), 1, temperature=12000.).run()
        np.testing.assert_allclose(actual, other.density_grid(xyz-shift, field),
                                   atol=1.e-11, rtol=1.e-10)
    assert not mf.density_grid(xyz[:0]).size


def test_centered_valence_basis(gfn):
    verify_frame(gfn, 'cpu')


@pytest.mark.parametrize('key', ['GFN1/fecl2/iefpcm', 'spGFN2/oh/slic'])
def test_quadrature(gfn, key):
    case = ref.native.CASES[key]
    if case.spin:
        require_data()
    mol = system(case.name)
    mf = gfn(mol, case.gfn, **case.settings()).run()
    grid = dft.gen_grid.Grids(mol)
    grid.level = 3
    grid.build()
    for field, total in [('density', sum(mf.nelec)), ('spin', mf.spin),
                         ('alpha', mf.nelec[0]), ('beta', mf.nelec[1]),
                         ('fod', mf.fod_analysis().n_fod)]:
        value = mf.density_grid(grid.coords, field, block_size=4096)
        assert abs(value@grid.weights-total) < 3.e-5


def verify_thermal(gfn, device):
    require_data()
    case = ref.native.CASES['spGFN2/oh/slic']
    mol = system('oh')
    options = case.settings()
    options['moist_options']['newton_tol'] = 1.e-13

    def run(t):
        kw = dict(options, temperature=case.temperature+t)
        return gfn(mol, 2, device=device, conv_tol=2.e-12, **kw).run()

    a = run(0)
    h = 4.
    displaced = [run(i*h) for i in ref.native.OFFSETS]
    xyz = np.random.default_rng(2027).normal(size=(123, 3))
    result = {}
    for field in ('density', 'spin', 'fod', 'alpha', 'beta'):
        p, q, r, s = [m.density_grid(xyz, field) for m in displaced]
        result[field] = a.density_grid(xyz, field, thermal=True)
        np.testing.assert_allclose(result[field], (p-8*q+8*r-s)/(12*h), atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(result['alpha']-result['beta'], result['spin'],
                               atol=1.e-16, rtol=0.)
    np.testing.assert_allclose(result['alpha']+result['beta'], result['density'],
                               atol=1.e-16, rtol=0.)


def test_thermal(gfn):
    verify_thermal(gfn, 'cpu')


def verify_cube(gfn, tmp_path, device):
    c = ref.native.CASES['GFN1/water/cosmo']
    mf = gfn(system(c.name), c.gfn, device=device, **c.settings()).run()
    path = tmp_path/'test.cube'
    box = dict(origin=[-2., -3., -1.], extent=[4., 5., 2.])
    field = mf.cube(path, 'fod', thermal=True, nx=11, ny=10, nz=13, block_size=197, **box)
    lines = path.read_text().splitlines()
    assert 'e/bohr^3/K' in lines[0]
    np.testing.assert_allclose(np.fromstring(lines[2], sep=' '), [3, *box['origin']])
    axes = np.array([s.split() for s in lines[3:6]], float)
    assert tuple(axes[:, 0]) == field.shape == (11, 10, 13)
    delta = np.array(box['extent'])/(np.array(field.shape)-1)
    np.testing.assert_allclose(axes[:, 1:], np.diag(delta), rtol=0., atol=6.e-11)
    atoms = np.array([s.split() for s in lines[6:9]], float)
    np.testing.assert_array_equal(atoms[:, :2], [[8, 6], [1, 1], [1, 1]])
    np.testing.assert_allclose(atoms[:, 2:], mf.xyz, rtol=0., atol=6.e-11)
    raw = np.fromstring('\n'.join(lines[9:]), sep=' ')
    np.testing.assert_allclose(field.ravel(), raw, rtol=6.e-12, atol=1.e-24)
    xyz = np.indices(field.shape).reshape(3, -1).T*delta+box['origin']
    expected = mf.density_grid(xyz, 'fod', thermal=True)
    np.testing.assert_allclose(field.ravel(), expected, rtol=1.e-11, atol=1.e-16)
    assert mf.cube(path, resolution=.5, **box).shape == (8, 10, 4)
    mf.cube(path, nx=5, ny=6, nz=7)
    start = np.fromstring(path.read_text().splitlines()[2], sep=' ')[1:]
    np.testing.assert_allclose(start, mf.xyz.min(0)-7., rtol=0., atol=6.e-11)


def test_cube(gfn, tmp_path):
    verify_cube(gfn, tmp_path, 'cpu')


def test_guards(gfn, tmp_path):
    a = gfn(system('water'), 2)
    path = tmp_path/'bad.cube'
    with pytest.raises(RuntimeError, match='converged'):
        a.density_grid(np.zeros((1, 3)))
    a.run()
    for coords in ([1., 2., 3.], [[1., 2.]], [[np.inf]*3], [[1j, 0, 0]]):
        with pytest.raises(ValueError, match='coords'):
            a.density_grid(coords)
    for options in ({'block_size': 0}, {'ny': 1}, {'nz': 1.5}, {'origin': [0., 0.]},
                    {'extent': [1., 0., 1.]}, {'resolution': 100.}, {'margin': -1.},
                    {'field': 'xyz'}, {'thermal': 'true'}):
        with pytest.raises(ValueError):
            a.cube(path, **options)
        assert not path.exists()
    a.mol.set_geom_(a.xyz+1., unit='bohr')
    with pytest.raises(RuntimeError, match='molecule changed'):
        a.cube(path)


def test_fod_boundary(gfn):
    require_data()
    mf = gfn(system('oh'), 2, temperature=1500., spin_polarized=True).run()
    with pytest.raises(ValueError, match='unresolved FOD'):
        mf.density_grid(mf.xyz, 'fod', thermal=True)
    assert np.isfinite(mf.density_grid(mf.xyz, 'spin', thermal=True)).all()
