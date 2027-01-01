"""Independent determinant, frame and RHF-limit checks for London MP2 VCD."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks import mp2_vcd as demo
from benchmarks import mp2_vcd_london as loops
from electrolites import mp2_vcd as mv, vibrations

POINT = np.array([1.2, -1.5, .8])


@pytest.fixture(scope='module')
def mf():
    return demo.reference()


@pytest.mark.parametrize('geometry,core', [(demo.WATER, 0), (demo.WATER, 1),
                                           (demo.PEROXIDE, 0), (demo.PEROXIDE, 2)])
def test_london_phase_loops(geometry, core):
    values = loops.check(demo.reference(geometry), POINT, core, .0016)
    assert values['moment'] < 1.e-12
    assert .23 < values['refined']/values['coarse'] < .27
    assert values['aat'] < 8.e-8
    assert values['apt'] < 5.e-9


@pytest.mark.parametrize('frozen', [0, 2])
def test_origin_law(mf, frozen):
    base = mv.kernel(mf, gauge='london', frozen=frozen)
    inputs = dict(frozen=frozen, origin=POINT)
    new = mv.kernel(mf, base['hessian'], gauge='london', **inputs)
    common = mv.tensors(mf, **inputs)
    for key in ('apt', 'apt_expectation', 'apt_velocity', 'dipole', 'dipole_expectation',
                'e_corr', 'gradient', 'norm_squared'):
        assert_allclose(base[key], new[key], atol=2.e-11, rtol=0.)
        assert_allclose(base[key], common[key], atol=2.e-11, rtol=0.)
    assert new['gauge'] == 'london' and 'lgoi_defined' not in new
    assert 'rotatory_strength_lgoi' not in new
    assert common['gauge'] == 'common'
    assert np.max(abs(new['aat']-common['aat'])) > .02
    shift = -.25*np.cross(POINT, base['apt_expectation'])
    assert_allclose(new['aat']-base['aat'], shift, atol=3.e-10, rtol=0)
    assert_allclose(base['apt_expectation'].sum(0), 0, atol=1.e-10)
    for kind in ['expectation', 'length', 'velocity']:
        now = new[kind]['rotatory_strength']
        old = base[kind]['rotatory_strength']
        if kind == 'expectation':
            assert_allclose(now, old, atol=2.e-8, rtol=0.)
        else:
            # Neither a relaxed energy derivative nor a momentum response
            # has the matching shift law for a normalized London MP2 state.
            assert np.max(abs(now-old)) > .1


@pytest.mark.parametrize('sign', [-1, 1])
def test_rotation_translation_and_reflection(mf, sign):
    rot = Rotation.from_rotvec([.23, .81, -.45]).as_matrix()
    rot[0] *= sign
    geom = mf.mol.atom_coords() @ rot+POINT
    other = demo.solve(mf.mol.set_geom_(geom, unit='Bohr', inplace=False))
    a = mv.kernel(mf, gauge='london', frozen=2)
    b = mv.kernel(other, gauge='london', origin=POINT, frozen=2)
    assert_allclose(b['aat'], sign*rot.T @ a['aat'] @ rot, atol=2.e-8)
    assert_allclose(b['apt_expectation'], rot.T @ a['apt_expectation'] @ rot, atol=2.e-8)
    for key in ('frequency', 'ir_intensity', 'rotatory_strength'):
        fac = sign if key == 'rotatory_strength' else 1
        assert_allclose(b['expectation'][key], fac*a['expectation'][key], atol=3.e-6)


def test_charged_translation():
    m = gto.M(atom='He 0 0 0;H .85 .12 .05', charge=1, basis='6-31g', verbose=0)
    mf = demo.solve(m)
    a = mv.kernel(mf, gauge='london')
    b = mv.tensors(demo.solve(m.set_geom_(m.atom_coords()+POINT, unit='Bohr', inplace=False)),
                   gauge='london')
    assert_allclose(b['dipole_expectation'], a['dipole_expectation']+POINT, atol=1.e-9)
    assert_allclose(b['aat']-a['aat'], .25*np.cross(POINT, a['apt_expectation']), atol=1.e-9)
    assert_allclose(a['apt_expectation'].sum(0), np.eye(3), atol=2.e-10)
    assert_allclose(a['expectation']['rotatory_strength'], 0., atol=1.e-7)


def test_uncorrelated_limit(mf, monkeypatch):
    # Set only the correlation contribution and its differential to zero.
    # The full RHF Hessian operator and all magnetic AO derivatives remain.
    ref = vibrations.vcd_tensors(mf, tol=1.e-11)
    monkeypatch.setattr(mv._Response, '_pair', lambda obj, g: np.zeros_like(obj.den))
    monkeypatch.setattr(mv._Response, 'amplitudes', lambda obj, pair, f: np.zeros_like(obj.den))
    value = mv.tensors(mf, gauge='london')
    for key in ('aat', 'apt'):
        assert_allclose(value[key], ref[key], atol=1.e-8, rtol=0)
    assert_allclose(value['apt_expectation'], ref['apt'], atol=1.e-8, rtol=0)


def test_input_and_integral_environment(mf):
    with pytest.raises(ValueError, match='gauge'):
        mv.tensors(mf, gauge='auto')
    with mf.mol.with_common_orig(POINT):
        before = mf.mol._env.copy()
        data = mv.tensors(mf, gauge='london', origin=-POINT)
        assert np.array_equal(before, mf.mol._env)
    assert_allclose(data['aat'], mv.tensors(mf, origin=-POINT, gauge='london')['aat'], atol=1.e-11)
