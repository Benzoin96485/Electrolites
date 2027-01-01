"""Electronic angular response, point currents, signs and rotor axes."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import spinor_rotation as ref
from electrolites import nuclear_isotopes, spinor_rotation as rot, x2c_spinor as sp

LABELS = ['HeH', 'LiH', 'water', 'H2']


@pytest.mark.parametrize('label', LABELS)
@pytest.mark.parametrize('negative,exponent', [(True, 0.), (False, 4.7)])
def test_finite_rotation_and_response(label, negative, exponent):
    v = ref.check(label, negative=negative, exponent=exponent)
    assert max(v['orbital'], v['spin']) < 5.e-9
    assert v['density'] < 1.e-9
    assert v['residual'] < 1.e-9 and v['reciprocity'] < 1.e-10
    assert max(v['g_nuc'], v['g_orbital'], v['g_spin']) < 1.e-9
    assert v['C_nuc'] < 5.e-10 and max(v['C_orbital'], v['C_spin']) < 1.e-5
    if negative:
        assert v['velocity'] < 3.e-7 and v['slopes'] < 5.e-8


@pytest.mark.parametrize('label', LABELS)
def test_nonrelativistic_limit(label):
    v = ref.nonrelativistic(label)
    a = np.array(v['errors'])
    assert np.all(a[1:] < .3*a[:-1]+1.e-10)
    g, c = v['extrapolated']
    assert g < 1.e-8 and c < 1.e-5


def test_dirac_hf():
    x = ref.hydrogen_fluoride()
    g, m = x['values']['nuclear']
    assert abs(g-.97314534) < 1.e-7
    assert abs(m-52.47420095) < 3.e-5


@pytest.fixture(scope='module')
def h2():
    return ref._state('H2', False, 20.)


def test_linear_rotor(h2):
    x = h2.rotation(density=True)
    axis = np.diff(h2.mol.atom_coords(), axis=0)[0]
    assert np.isinf(x.rotational_constants).sum() == 1
    for a in (x.rotational_g, x.spin_rotation):
        assert_allclose(a.nuclear @ axis, 0., atol=1.e-11)
        assert_allclose(a.electronic @ axis, 0., atol=1.e-11)
        assert_allclose(a.isotropic, np.trace(a.total, axis1=-2, axis2=-1)/3)
        assert_allclose(a.electronic, a.positive_orbital+a.positive_spin+
                        a.negative_orbital+a.negative_spin, atol=1.e-11)
    assert_allclose(x.spin_rotation.total[0], x.spin_rotation.total[1], atol=1.e-8)
    for d in x.rkb_density:
        assert_allclose(d, d.T.conj(), atol=2.e-11)
        assert_allclose(d, -sp.time_reversal(d, components=4), atol=2.e-10)


def test_spin_and_mass_independent(h2):
    h = h2.rotation()
    d = nuclear_isotopes.lookup('H', 2)
    z = h2.rotation([1, 0], g_factors={1: d, 0: 0.})
    assert z.isotopes == (2, None) and z.atoms == (1, 0)
    assert_allclose(z.center, h.center)
    assert_allclose(z.rotational_g.total, h.rotational_g.total, atol=1.e-12)
    assert_allclose(z.spin_rotation.total[0], h.spin_rotation.total[1]*d.g_N/h.g_factors[1])
    assert_allclose(z.spin_rotation.total[1], 0.)
    doubled = h2.rotation(mass=2*h.mass)
    assert_allclose(2*doubled.rotational_g.total, h.rotational_g.total, atol=1.e-11)
    assert_allclose(2*doubled.spin_rotation.total, h.spin_rotation.total, atol=1.e-10)
    mixed = h2.rotation(mass=[1.007825, 2.014102], g_factors={1: d})
    assert np.linalg.norm(mixed.center-h.center) > .1
    assert not np.allclose(mixed.rotational_g.total, h.rotational_g.total)


def test_frame_covariance():
    m = ref._molecule('water')
    m.nucmod = 'gauss'
    m.build(False, False)
    r = Rotation.from_rotvec([.26, .1, -.37]).as_matrix()
    n = m.set_geom_(m.atom_coords() @ r.T+[.1, .7, -.2], unit='Bohr', inplace=False)
    a, b = [sp.solve(mol, light_speed=12., conv_tol=1.e-13, conv_tol_grad=1.e-10)
            .rotation([2, 0]) for mol in (m, n)]
    assert min(a.zeta) > 0.
    assert_allclose(r @ a.center+[.1, .7, -.2], b.center, atol=1.e-12)
    for attr in ('nuclear', 'positive_orbital', 'positive_spin', 'negative_orbital',
                 'negative_spin', 'total'):
        for name, tol in [('spin_rotation', 2.e-5), ('rotational_g', 1.e-9)]:
            v, w = (getattr(getattr(res, name), attr) for res in (a, b))
            assert_allclose(r @ v @ r.T, w, atol=tol, rtol=0.)


def test_empty(h2):
    x = h2.rotation(atoms=())
    assert x.spin_rotation.total.shape == (0, 3, 3)
    assert x.rkb_density is None
    assert_allclose(x.rotational_g.total, h2.rotation().rotational_g.total, atol=1.e-11)


def test_full_occupied():
    m = gto.M(atom='He 0 0 0; He 0 0 1.6', basis='sto-3g', verbose=0)
    x = sp.solve(m).rotation(atoms=(), density=True, negative=False)
    assert_allclose(x.rkb_density, 0.)
    assert_allclose(x.rotational_g.electronic, 0.)


def test_guards(h2):
    with pytest.raises(TypeError):
        rot.kernel(h2.mol)
    with pytest.raises(NotImplementedError):
        ref._state('H', False, 12.).rotation()
    with pytest.raises(NotImplementedError):
        sp.solve(h2.mol, field=(.002, 0., 0.)).rotation()
    with pytest.raises(ValueError):
        sp.solve(gto.M(atom='He 0 0 0', basis='6-31g', verbose=0)).rotation()
    for kw in [dict(atoms=[2]), dict(atoms=[1, 1]), dict(g_factors={'C': 0.}),
               dict(mass=[-1., 1.]), dict(mass=[2.]), dict(magnetization=-1)]:
        with pytest.raises(ValueError):
            h2.rotation(**kw)
    with pytest.raises(TypeError):
        h2.rotation(negative=1)
    with pytest.raises(MemoryError):
        h2.rotation(max_memory=1.e-7)
