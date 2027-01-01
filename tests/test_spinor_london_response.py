"""Moving-basis magnetism of closed-shell Dirac-Coulomb determinants."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks import spinor_london_finite as finite
from benchmarks import spinor_london_response as ref
from electrolites import spinor_london_response as sl, x2c_spinor as sp
from electrolites import spinor_doublet as sd, _spinor_magnetic as mag

MODES = [('common', 'rkb'), ('common', 'rmb'), ('london', 'rkb'), ('london', 'rmb')]


@pytest.fixture(scope='module')
def state():
    return ref._state('HeH', False, 12.)


@pytest.mark.parametrize('gauge,balance', MODES)
@pytest.mark.parametrize('label', ['HeH', 'HHeH'])
def test_displaced_scf(gauge, balance, label):
    r = finite.check(label, gauge=gauge, balance=balance, anchor=(.3, -.8, .9))
    assert r['energy'] < 2.e-10 and r['density'] < 1.e-9
    e, s, d = r['errors']
    assert e < 2.e-7 and s < 2.e-9 and d < 5.e-8
    assert r['reciprocity'] < 1.e-10


@pytest.mark.parametrize('gauge,balance', MODES)
@pytest.mark.parametrize('label', ['HeH', 'water'])
def test_full_spinor_eri(gauge, balance, label):
    v = ref.fock(ref._state(label, False, 12.), gauge, balance)
    assert max(v) < 2.e-11


@pytest.mark.parametrize('gauge,balance', MODES)
def test_metric_and_derivative_orders(state, gauge, balance):
    sys = state._system
    r = state.london_response([1, 0], gauge=gauge, balance=balance, density=True)
    assert r.atoms == (1, 0) and r.nullity == 0 and r.residual < 1.e-10
    assert_allclose(r.shielding, r.reverse_shielding, atol=3.e-13, rtol=0.)
    assert_allclose(r.magnetizability, r.magnetizability.T, atol=2.e-13, rtol=0.)
    assert_allclose(r.ppm, (r.relaxation.ppm+r.normalization.ppm+r.direct.ppm), atol=1.e-9)
    assert_allclose(r.isotropic, sum(x.isotropic for x in
                                    (r.relaxation, r.normalization, r.direct)), atol=1.e-13)
    mol = mag._anchored(state.mol, r.origin)
    s1 = .5*sd._field_matrices(sys, mol, r.origin, balance)[1]
    t = np.linalg.inv(sys.ao)
    d, dd = state.rkb_density, r.rkb_density
    s = t.T @ t
    # First derivative of the nonorthogonal idempotency condition P S P=P.
    assert_allclose(dd @ s @ d+d @ s @ dd+d @ s1 @ d, dd, atol=4.e-13, rtol=0.)
    assert_allclose(np.trace(dd @ s+d @ s1, axis1=1, axis2=2), 0., atol=1.e-13)
    fixed = state.magnetic_response(atoms=r.atoms, density=True, origin=r.origin)
    assert_allclose(r.nuclear_density, fixed.nuclear_density, atol=1.e-12, rtol=0.)
    if (gauge, balance) == ('common', 'rkb'):
        assert_allclose(r.shielding, fixed.shielding, atol=1.e-13)
        assert_allclose(r.magnetizability, fixed.magnetizability, atol=1.e-12)
        assert_allclose(dd, fixed.rkb_density, atol=1.e-12)


@pytest.mark.parametrize('label', ['H2', 'HeH', 'LiH', 'water'])
def test_nonrelativistic_tensors(label):
    v = ref.nonrelativistic(label)
    e = np.array(v['errors'])
    assert np.all(e[1:] < .29*e[:-1])
    chi, ppm = v['extrapolated']
    assert chi < 5.e-8 and ppm < 1.e-5


def test_nuclear_model_rotation_and_translation():
    m = finite.system('HHeH')
    m.nucmod = 'gauss'
    m.build(False, False)
    r = Rotation.from_rotvec([.21, -.04, .43]).as_matrix()
    n = m.set_geom_(m.atom_coords() @ r.T+np.array([-.2, .1, 3.2]), unit='bohr', inplace=False)
    a, b = [sp.solve(mol, light_speed=12., conv_tol=1.e-13,
                     conv_tol_grad=1.e-10).london_response([2, 0]) for mol in (m, n)]
    assert min(a.zeta) > 0.
    assert_allclose(r @ a.magnetizability @ r.T, b.magnetizability, atol=2.e-9, rtol=0.)
    assert_allclose(r @ a.shielding @ r.T, b.shielding, atol=2.e-10, rtol=0.)


def test_empty_nuclear_set(state):
    r = sl.kernel(state, atoms=())
    assert r.ppm.shape == (0, 3, 3) and r.reverse_shielding.shape == (0, 3, 3)
    assert r.isotropic_ppm.shape == (0,)
    assert r.rkb_density is None and r.nuclear_density is None
    assert_allclose(r.magnetizability, sl.kernel(state).magnetizability, atol=1.e-12)


def test_validation(state):
    with pytest.raises(TypeError):
        sl.kernel(state.mol)
    with pytest.raises(NotImplementedError):
        sl.kernel(ref._state('H', False, 12.))
    with pytest.raises(NotImplementedError):
        sl.kernel(sp.solve(state.mol, field=(0., 0., .001)))
    for options in (dict(gauge=''), dict(balance='none'), dict(origin=np.zeros(3)),
                    dict(atoms=[0, 0]), dict(atoms=[2]), dict(magnetization=-1.)):
        with pytest.raises(ValueError):
            sl.kernel(state, **options)
    with pytest.raises(MemoryError):
        sl.kernel(state, max_memory=1.e-7)


@pytest.mark.parametrize('gauge,balance', MODES)
def test_three_sources(state, gauge, balance, monkeypatch):
    options = dict(atoms=[1, 0], gauge=gauge, balance=balance, magnetization=2.8)
    ref = sl.kernel(state, **options)

    def reject(*args):
        raise AssertionError('shielding needs no second field derivative of the ERI')

    monkeypatch.setattr(sl.eri, 'curvature', reject)
    assert_allclose(sl.shielding(state, **options), ref.ppm, atol=3.e-9, rtol=0.)


def test_eri_layer_streaming():
    from pyscf import gto
    mol = gto.M(atom='He .2 -.2 .6; He 0 0 -.22', basis='6-31g**', cart=True, verbose=0)
    end = mol.nbas
    shells = (end, end-1, end-2, end-1)
    size = mol.ao_loc_nr()[list(shells)]
    rng = np.random.default_rng(682)
    vals = rng.normal(size=(*size[2:], 2, 2, 2, 2))
    p = vals[..., 0]+1j*vals[..., 1]
    g = mol.intor('int2e_cart', shls_slice=tuple(t for s in shells for t in (0, s)))
    target = np.einsum('pqrs,rsxij->pqxij', g, p)
    n = max(np.diff(mol.ao_loc_nr()))
    budget = 24*n*n*size[1]*size[3]
    got = sl.eri._layers(np, mol, shells[:2], shells[2:], p, budget)
    assert_allclose(got, target, atol=2.e-12)
    with pytest.raises(MemoryError):
        sl.eri._layers(np, mol, shells[:2], shells[2:], p, 1)
