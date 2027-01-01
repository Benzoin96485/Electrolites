"""Independent MP2 force, polar and magnetic response controls."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, scf

from benchmarks import mp2_vcd as demo, mp2_vcd_orca as native
from electrolites import mp2_vcd as mv


@pytest.fixture(scope='module')
def ref():
    return demo.reference()


@pytest.fixture(scope='module')
def full(ref):
    return mv.kernel(ref)


# Independent electronic AATs (apyib), archived with the Crawford group pycc tests.
# Numerical data sources and geometry are specified in M3_MP2_VCD.md.
@pytest.mark.parametrize('frozen,values,speed', [
    (0, [-.00452027, .02808062, -.11644060, -.16918159, -.17323102, -.18817788, .14146044],
     [.95836464, .17156159, .10371825, .32086739, .04286371, 6.80543370, .16251338, .26002860]),
    (2, [-.00452025, .02808068, -.11644088, -.16918189, -.17326318, -.18819783, .14143838],
     [.95836834, .17156195, .10371842, .32086827, .04286475, 6.80538456, .16250689, .26002293]),
])
def test_peroxide_components(ref, frozen, values, speed):
    result = mv.tensors(ref, frozen=frozen)
    mol = ref.mol
    nuc = .25*np.cross(mol.atom_coords()[:, None], mol.atom_charges()[:, None, None]*np.eye(3))
    el = (result['aat']-nuc).reshape(-1, 3)
    vg = result['apt_velocity'].reshape(-1, 3)
    assert_allclose(el[[0, 0, 1, 2, 6, 7, 8], [0, 2, 1, 0, 2, 1, 0]], values, atol=1.e-8, rtol=0)
    assert_allclose(vg[[0, 0, 0, 1, 2, 6, 6, 8], [0, 1, 2, 1, 0, 0, 2, 0]], speed,
                    atol=1.e-8, rtol=0)
    assert_allclose(result['apt'].sum(0), 0., atol=1.e-9)
    assert result['norm_squared'] > 1.
    assert result['response_residual'] < 1.e-10


def test_water_ccpvdz():
    mf = demo.reference(demo.WATER, 'cc-pvdz')
    mol = mf.mol
    nuc = .25*np.cross(mol.atom_coords()[:, None], mol.atom_charges()[:, None, None]*np.eye(3))
    el = (mv.tensors(mf)['aat']-nuc).reshape(-1, 3)
    expected = np.zeros((9, 3))
    expected[[0, 1], [1, 0]] = .1344969130, -.1531649831
    expected[[3, 6], 1:] = [[-.1289334907, .1522846408], [-.1289334907, -.1522846408]]
    expected[[4, 7], 0] = .0925725477
    expected[[5, 8], 0] = -.1534201482, .1534201482
    assert_allclose(el, expected, atol=2.e-9, rtol=0)


@pytest.mark.parametrize('frozen', [0, 1])
def test_complex_determinants(frozen):
    # The finite fields reoptimize the entire wavefunction. Apply independent
    # random phases even to the virtual orbitals at every displacement.
    mf = demo.reference(demo.WATER)
    data = demo.check(mf, frozen, [1.2, -.32, 2.], False, .0018)
    assert data['error'] < 2.e-7


@pytest.mark.parametrize('frozen', [0, 2])
def test_mixed_energy(ref, frozen):
    x = np.random.default_rng(44).normal(size=(4, 3))
    x /= np.linalg.norm(x)
    field = np.array([.16, -.7, .65])
    r = mv.kernel(ref, frozen=frozen)
    a, b = demo.difference(ref, x, frozen, .006)
    assert_allclose((r['gradient']*x).sum(), a, atol=2.e-8, rtol=0)
    assert_allclose(np.einsum('abij,ai,bj', r['hessian'], x, x), b, atol=2.e-7, rtol=0)
    mixed = demo.difference(ref, x, frozen, .006, field)
    assert_allclose(np.einsum('aix,ai,x', r['apt'], x, field), mixed, atol=2.e-7, rtol=0)
    assert_allclose(r['hessian'].sum(1), 0., atol=5.e-9)
    assert r['hessian_asymmetry'] < 1.e-9
    assert 'hessian' not in mv.kernel(ref, r['hessian'], frozen=frozen)


def test_origin_and_phase(ref, full):
    point = np.array([2.1, -1.3, .9])
    before = ref.mol._env.copy()
    shift = mv.kernel(ref, full['hessian'], origin=point)
    np.testing.assert_array_equal(ref.mol._env, before)
    assert_allclose(shift['aat'], full['aat']-.25*np.cross(point, full['apt_velocity']),
                    atol=2.e-10)
    assert_allclose(shift['rotatory_strength_lgoi'], full['rotatory_strength_lgoi'], atol=1.e-8)
    assert_allclose(shift['velocity']['rotatory_strength'], full['velocity']['rotatory_strength'],
                    atol=1.e-8)
    assert abs(shift['length']['rotatory_strength']-full['length']['rotatory_strength']).max() > .1
    changed = ref.copy()
    changed.mo_coeff = ref.mo_coeff*np.where(np.arange(ref.mol.nao) % 2, -1., 1.)
    other = mv.tensors(changed)
    for key in ('apt', 'apt_velocity', 'aat', 'dipole', 'gradient'):
        assert_allclose(other[key], full[key], atol=2.e-10)


def test_parity_and_mass(ref, full):
    xyz = ref.mol.atom_coords()
    mirror = ref.mol.set_geom_(xyz*[-1., 1., 1.], unit='Bohr', inplace=False)
    opposite = mv.kernel(demo.solve(mirror))
    for gauge in ('length', 'velocity'):
        for key in ('frequency', 'ir_intensity', 'rotatory_strength'):
            sign = -1 if key == 'rotatory_strength' else 1
            assert_allclose(opposite[gauge][key], sign*full[gauge][key], atol=1.e-6, rtol=1.e-7)
    assert_allclose(opposite['rotatory_strength_lgoi'], -full['rotatory_strength_lgoi'], atol=1.e-6)
    heavy = mv.kernel(ref, full['hessian'], mass=[2., 2., 16., 16.])
    assert heavy['length']['frequency'][-1] < full['length']['frequency'][-1]
    assert full['velocity']['all_frequencies'][0] < 0.


def test_velocity_dark_and_empty_modes(ref, full):
    dark, ok = mv._invariant(dict(polar=np.eye(3)),
                             dict(polar=np.zeros((3, 3)), rotatory_strength=np.zeros(3)))
    assert np.isnan(dark).all() and not ok.any()
    empty = mv.kernel(ref, full['hessian'], cutoff=1.e6)
    assert empty['rotatory_strength_lgoi'].size == 0


def test_spectrum_tables():
    first, *bands = demo.spectrum()
    assert first['gradient'] < 1.e-8 and first['frequency'] < .0051
    assert len(bands) == 4
    for row in bands:
        assert row['ir'] < .001 and row['strength'] < .0025 and row['same_sign']


def test_native():
    data = json.loads(native.DATA.read_text())
    assert set(data) == set(native.inputs())
    for name in ('mp2an', 'mp2anvcd'):
        assert not data[name]['normal'] and data[name]['diagnostic'] == native.REJECT
    assert data['hf-anvcd']['normal'] and data['hf-anvcd']['vcd']
    errors = native.compare(data)
    assert errors['ccstrict']['gradient'] < 1.e-8
    assert errors['ccstrictcore']['gradient'] < 1.e-8
    assert errors['ccnumstrict2']['apt'] < 1.e-6
    assert errors['ccnumstrict8']['hessian'] < 5.e-7
    assert errors['ccnumstrict8']['frequency'] < .005
    assert errors['ccnumstrict1']['frequency'] < errors['ccnum']['frequency']/5


@pytest.mark.parametrize('count', [-1, 9, .5, True])
def test_bad_core(ref, count):
    with pytest.raises(ValueError, match='frozen'):
        mv.tensors(ref, frozen=count)


@pytest.mark.parametrize('point', [[0., 0.], [0., np.nan, 0.], [1j, 0., 0.]])
def test_bad_origin(ref, point):
    with pytest.raises((ValueError, NotImplementedError)):
        mv.kernel(ref, origin=point)


def test_reference_validation(ref):
    mf = ref.copy()
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        mv.tensors(mf)
    mf = ref.copy()
    mf.mo_energy = ref.mo_energy.copy()
    mf.mo_energy[2] = mf.mo_energy[1]
    with pytest.raises(ValueError, match='degenerate'):
        mv.tensors(mf, frozen=2)
    mf.mo_energy = ref.mo_energy+.02
    with pytest.raises(ValueError, match='canonical'):
        mv.tensors(mf)
    mf = ref.copy()
    mf.max_memory = 0.
    with pytest.raises(MemoryError):
        mv.tensors(mf)
    for obj in (dft.RKS(ref.mol), scf.UHF(ref.mol), ref.density_fit()):
        obj.converged = True
        obj.mo_coeff, obj.mo_occ = ref.mo_coeff, ref.mo_occ
        with pytest.raises(NotImplementedError):
            mv.tensors(obj)


def test_linear_and_charged():
    plus = demo.solve(gto.M(atom='He 0 0 0;H .85 .12 .05', charge=1, basis='6-31g', verbose=0))
    ions = mv.kernel(plus)
    assert_allclose(ions['apt'].sum(0), np.eye(3), atol=1.e-8)
    assert_allclose(ions['length']['rotatory_strength'], 0., atol=1.e-7)
    assert len(ions['velocity']['all_frequencies']) == 1
