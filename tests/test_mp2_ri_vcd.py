"""Complex normalized determinants, frame laws and fitted London pair integrals."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks.mp2_ri_vcd import GAUGES, MASS, POINT, check, fitted, ri, system
from electrolites import mp2_ir, mp2_vcd
from electrolites._mp2_ri_response import Interactions


@pytest.mark.parametrize('method', ri.METHODS)
@pytest.mark.parametrize('gauge', GAUGES)
@pytest.mark.parametrize('label,frozen', [('water', 1), ('cart', 0),
                                          ('peroxide', 0), ('peroxide', 2)])
def test_determinants(label, method, frozen, gauge):
    london = gauge == 'london'
    data = check(label, method, frozen, gauge, probe=london)
    assert data['moment'] < 2.e-11
    assert data['refined'] < .32*data['coarse']
    assert data['aat'] < 7.e-8
    assert data['apt_expectation'] < 5.e-9
    assert data['apt_velocity'] < 1.e-7
    if london:
        assert data['fixed_fit'] > 5.e-6


@pytest.mark.parametrize('method', ri.METHODS)
def test_london_fit(method):
    mol = system('water')
    mf = ri.solve(mol, method=method)
    op = Interactions(mf, ri.PAIR, True, magnetic=True)
    op.build(np.eye(mol.nao))
    dg = np.stack(list(op.london()))
    assert_allclose(dg, -dg.swapaxes(-4, -3).swapaxes(-2, -1), atol=1.e-12)
    assert_allclose(dg, dg.transpose(0, 1, 4, 5, 2, 3), atol=1.e-12)
    for i in op.fits:
        basis = ri.PAIR if i == -1 else mf.with_df.auxbasis
        # The imaginary part of the two-factor polynomial is linear.
        explicit = np.array([fitted(mol, basis, h).imag for h in np.eye(3)])
        assert_allclose(dg[:, i], explicit, atol=2.e-11, rtol=0)


@pytest.mark.parametrize('method', ri.METHODS)
@pytest.mark.parametrize('gauge,partner', [('common', 'velocity'), ('london', 'expectation')])
def test_origin_and_energy_response(method, gauge, partner):
    mf = ri.solve(system('peroxide'), method=method)
    kw = dict(frozen=2, mass=MASS, auxbasis=ri.PAIR)
    a = mp2_vcd.kernel(mf, gauge=gauge, **kw)
    b = mp2_vcd.kernel(mf, a['hessian'], gauge=gauge, origin=POINT, **kw)
    ir = mp2_ir.kernel(mf, **kw)
    assert 'hessian' not in b
    for key in ('apt', 'gradient', 'dipole', 'e_corr', 'hessian'):
        assert_allclose(a[key], ir[key], atol=2.e-10, rtol=0)
    assert_allclose(a['length']['ir_intensity'], ir['ir_intensity'], atol=2.e-8)
    assert np.max(abs(a['apt_expectation']-a['apt'])) > 1.e-3
    shift = -.25*np.cross(POINT, a['apt_'+partner])
    assert_allclose(b['aat']-a['aat'], shift, atol=5.e-10, rtol=0)
    for key in ('apt', 'apt_expectation', 'apt_velocity', 'dipole', 'dipole_expectation'):
        assert_allclose(a[key], b[key], atol=2.e-10, rtol=0)
    assert_allclose(b[partner]['rotatory_strength'], a[partner]['rotatory_strength'], atol=2.e-7)
    if gauge == 'common':
        assert_allclose(a['rotatory_strength_lgoi'], b['rotatory_strength_lgoi'], atol=2.e-7)
    assert np.max(abs(a['length']['rotatory_strength']-b['length']['rotatory_strength'])) > .01


@pytest.mark.parametrize('gauge', GAUGES)
def test_reflection_and_shift(gauge):
    mol = system('peroxide')
    rot = Rotation.from_rotvec([.38, -.27, .59]).as_matrix()
    rot[1] *= -1
    other = mol.set_geom_(mol.atom_coords() @ rot+POINT, unit='Bohr', inplace=False)
    a, b = [mp2_vcd.kernel(ri.solve(m, method='jk'), auxbasis=ri.PAIR, gauge=gauge,
                           origin=o, mass=MASS) for m, o in ((mol, np.zeros(3)), (other, POINT))]
    assert_allclose(b['aat'], -rot.T @ a['aat'] @ rot, atol=1.e-8)
    for key in ('apt', 'apt_velocity', 'apt_expectation'):
        assert_allclose(b[key], rot.T @ a[key] @ rot, atol=1.e-8)
    for kind in ('length', 'velocity', 'expectation'):
        for key in ('frequency', 'rotatory_strength', 'ir_intensity'):
            sign = -1 if key == 'rotatory_strength' else 1
            assert_allclose(b[kind][key], sign*a[kind][key], atol=5.e-6)


def test_charged_cartesian():
    mol = system('cart')
    other = mol.set_geom_(mol.atom_coords()+POINT, unit='Bohr', inplace=False)
    a, b = [mp2_vcd.tensors(ri.solve(m, method='j'), auxbasis=ri.PAIR, gauge='london')
            for m in [mol, other]]
    assert_allclose(a['apt_expectation'].sum(0), np.eye(3), atol=2.e-9)
    assert_allclose(b['dipole_expectation']-a['dipole_expectation'], POINT, atol=1.e-9)
    assert_allclose(b['aat']-a['aat'], .25*np.cross(POINT, a['apt_expectation']), atol=1.e-9)


def test_no_exact_integrals_in_rijk(monkeypatch):
    mol = system('water')
    mf = ri.solve(mol, method='jk')
    intor = type(mol).intor

    def guarded(self, name, *args, **kwargs):
        assert not name.startswith('int2e')
        return intor(self, name, *args, **kwargs)

    monkeypatch.setattr(type(mol), 'intor', guarded)
    kw = dict(frozen=1, gauge='london', origin=-POINT)
    with mol.with_common_orig(POINT):
        before = mol._env.copy()
        a = mp2_vcd.tensors(mf, auxbasis={'H': ri.PAIR, 'O': ri.PAIR}, **kw)
        assert np.array_equal(before, mol._env)
    b = mp2_vcd.tensors(mf, auxbasis=ri.PAIR, **kw)
    assert_allclose(a['aat'], b['aat'], atol=1.e-11, rtol=0)
    with pytest.raises(ValueError, match='auxiliary'):
        mp2_vcd.tensors(mf, auxbasis='')
    with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
        mp2_vcd.tensors(mf)
    mf.max_memory = 0
    with pytest.raises(MemoryError):
        mp2_vcd.tensors(mf, auxbasis='auto', **kw)


def test_orca7_scope_and_electric_derivatives():
    import json
    from benchmarks import mp2_ri_vcd_orca as native

    data = json.loads(native.DATA.read_text())
    assert len(data) == 17
    assert data['hf-anvcd']['status'] == 0 and data['hf-anvcd']['vcd']
    errors = native.compare(data, diagnostic=True)
    for name in native.BACKENDS:
        for job, reason in native.REJECTIONS.items():
            case = data[f'{name}-{job}']
            assert case['status'] == 25 and not case['vcd'] and case['diagnostic'] == reason
        lo, hi = (errors[f'{name}-num{i}'] for i in (2, 1))
        assert hi['apt'] < 2.e-7
        assert .22 < hi['apt']/lo['apt'] < .28
        if name == 'jk':
            for row in (lo, hi):
                assert 6.e-5 < row['hessian'] < 7.e-5
                assert .29 < row['frequency'] < .31
                assert row['probe_hessian'] < 1.e-8
                assert row['probe_frequency'] < .001
                assert row['probe_asymmetry'] > 1.e-5
        else:
            for key in ('frequency', 'ir', 'hessian'):
                assert .22 < hi[key]/lo[key] < .28
            assert hi['frequency'] < .004
            assert hi['ir'] < 6.e-5
            assert hi['hessian'] < 5.e-7
