"""Polar surface areas on van der Waals and isodensity surfaces."""
import numpy as np
import pytest

from pyscf import gto, scf
from pyscf.data import radii

from electrolites import polar_surface as ps

BOHR = radii.BOHR
FORMAMIDE = """C 0.0000 0.4200 0.0000; O 1.1980 0.2320 0.0000; N -0.9380 -0.5630 0.0000
H -0.4400 1.4240 0.0000; H -0.6700 -1.5360 0.0000; H -1.9150 -0.3150 0.0000"""


@pytest.fixture(scope='module')
def formamide():
    mol = gto.M(atom=FORMAMIDE, basis='def2-svp', verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-11)


def gaussian(atoms, alpha=.3):
    """One s Gaussian per helium, doubly occupied: rho = 2 (2a/pi)^1.5 exp(-2 a r^2)."""
    mol = gto.M(atom=atoms, basis={'He': [[0, [alpha, 1.]]]}, verbose=0)
    return scf.RHF(mol), 2*np.eye(mol.nao)


def gaussian_radius(isovalue, alpha=.3):
    return np.sqrt(np.log(2*(2*alpha/np.pi)**1.5/isovalue)/(2*alpha))*BOHR


# ---------------------------------------------------------- atomic spheres
def test_polar_atoms(formamide):
    mol = formamide.mol
    assert list(ps.polar_atoms(mol)) == [1, 2, 4, 5]
    assert list(ps.polar_atoms(mol, elements=(6,))) == [0, 1, 2, 4, 5]
    assert list(ps.polar_atoms(mol, atoms=(3,))) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        ps.polar_atoms(mol, atoms=(6,))


def test_two_overlapping_spheres():
    d, a, b = 2., 1.52, 1.7
    mol = gto.M(atom=f'O 0 0 0; C 0 0 {d}', basis='sto-3g', verbose=0)
    want = []
    for r, s in ((a, b), (b, a)):
        want.append(2*np.pi*r*(r+(d*d+r*r-s*s)/(2*d)))      # sphere without the cap
    r = ps.van_der_waals(mol, npoints=5810)
    assert np.allclose(r['atom_area'], want, rtol=2.e-3)
    assert np.isclose(r['polar_area'], r['atom_area'][0])
    big = ps.van_der_waals(mol, scale=1.2, element_radii={6: 1.0})
    alone = ps.van_der_waals(gto.M(atom='C 0 0 0', basis='sto-3g', verbose=0), element_radii={6: 1.})
    assert np.isclose(alone['area'], 4*np.pi) and big['area'] < 4*np.pi*1.44*(1.52**2+1)


def test_orca_values(formamide):
    """ORCA 7.0.0, DoPSA and PrintNonPSA."""
    r = ps.van_der_waals(formamide.mol)
    orca = [14.317593, 17.983573, 11.202959, 6.142566, 6.938423, 6.937459]
    assert np.allclose(r['atom_area'], orca, atol=1.e-4)
    assert abs(r['polar_area']-43.062414) < 1.e-4
    assert abs(r['nonpolar_area']-20.460159) < 1.e-4


# --------------------------------------------------------------- isodensity
@pytest.mark.parametrize('isovalue', [1.e-3, 2.e-3, 1.e-2])
def test_single_gaussian(isovalue):
    mf, dm = gaussian('He .1 .2 .3')
    r0 = gaussian_radius(isovalue)
    errors = []
    for h in (.4, .2):
        r = ps.isodensity(mf, dm, isovalue=isovalue, spacing=h)
        da, dv = r['area']-4*np.pi*r0**2, r['volume']-4*np.pi*r0**3/3
        assert abs(da) < 1.2*r['error']['area'] and abs(dv) < 1.2*r['error']['volume']
        errors.append((da, dv))
    ratio = np.divide(*errors)
    assert np.all(abs(ratio-4) < .4)                        # second order


def test_far_atoms_are_additive():
    one = ps.isodensity(*gaussian('He 0 0 0'), spacing=.25)
    two = ps.isodensity(*gaussian('He 0 0 0; He 0 0 12'), spacing=.25, polar=[1])
    tol = 2*one['error']['area']
    assert np.allclose(two['atom_area'], one['area'], atol=tol)
    assert abs(two['volume']-2*one['volume']) < 2*tol
    assert np.isclose(two['polar_area'], two['atom_area'][1])
    assert abs(two['atom_area'][0]-two['atom_area'][1]) < 1.e-6+tol


def test_rotation_and_translation(formamide):
    mol = formamide.mol
    ref = ps.isodensity(formamide, return_mesh=True)
    rng = np.random.default_rng(3)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    for turn, shift in ((np.eye(3), rng.normal(size=3)), (q, 0)):
        x = mol.atom_coords() @ turn.T+shift
        m = gto.M(atom=[(mol.atom_symbol(k), x[k]) for k in range(mol.natm)], unit='B',
                  basis='def2-svp', verbose=0)
        r = ps.isodensity(scf.RHF(m).run(conv_tol=1.e-11))
        scale = 1.e-6 if turn is not q else 1.
        for key in ('area', 'polar_area', 'volume'):
            assert abs(r[key]-ref[key]) < scale*ref['error'][key]
    tri = ref['mesh']
    s = .5*np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    assert abs(s.sum(axis=0)).max() < 1.e-9                 # closed surface
    assert np.isclose(np.linalg.norm(s, axis=1).sum()*BOHR**2, ref['area'], rtol=1.e-10)
    assert np.isclose(ref['polar_area']+ref['nonpolar_area'], ref['area'])


def test_mesh_vertices_are_on_the_surface(formamide):
    from pyscf.dft import numint
    r = ps.isodensity(formamide, spacing=.25, return_mesh=True)
    ao = numint.eval_ao(formamide.mol, r['mesh'].reshape(-1, 3)[::7])
    rho = numint.eval_rho(formamide.mol, ao, formamide.make_rdm1())
    assert abs(np.log(rho/1.e-3)).max() < .1


def test_open_shell_density():
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='def2-svp', spin=1, verbose=0)
    mf = scf.UHF(mol).run()
    a = ps.isodensity(mf)
    b = ps.isodensity(mf, mf.make_rdm1())
    assert np.isclose(a['area'], b['area']) and np.isclose(a['polar_area'], a['area'])


def test_input_errors(formamide):
    for kw in (dict(isovalue=0.), dict(spacing=-1.), dict(spacing=.01), dict(isovalue=1.e9),
               dict(element_radii={6: 0.})):
        with pytest.raises(ValueError):
            ps.isodensity(formamide, **kw)
    with pytest.raises(ValueError):
        ps.van_der_waals(formamide.mol, npoints=100)


def test_gpu(formamide):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    a = ps.isodensity(formamide)
    b = ps.isodensity(formamide, cupy.asarray(formamide.make_rdm1()))
    assert np.allclose(a['atom_area'], b['atom_area'], atol=1.e-8)
    assert abs(a['volume']-b['volume']) < 1.e-8
