"""Field and moment order, two independent representations, gauge and NICS."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks import mp2_shielding_orca as native
from benchmarks.mp2_shielding import MODELS, ORIGIN, POINT, check, mp2_shielding, ri, system
from electrolites import mp2_density_motion, mp2_magnetic, mp2_rotation, nmr


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
@pytest.mark.parametrize('gauge', ['giao', 'common', 'site'])
@pytest.mark.parametrize('label,frozen', [('water', 1), ('cart', 0), ('peroxide', 2)])
def test_energy(model, gauge, label, frozen):
    row = check(model, label, frozen, gauge)
    assert row['scf'] < 1.e-5
    assert row['corr'] < 1.e-7
    assert row['corr_transposed'] > .005


@pytest.mark.parametrize('origin', ['giao', 'charge', 'nuclear', ORIGIN])
@pytest.mark.parametrize('label,frozen', [('peroxide', 2), ('cart', 0)])
def test_independent_ri(label, frozen, origin):
    mf = ri.solve(system(label), method='exact')
    points = [*mf.mol.atom_coords(), POINT]
    kw = dict(points=points, origin=origin, frozen=frozen, c_os=1.2, c_ss=1/3, auxbasis=ri.PAIR)
    a = mp2_shielding.kernel(mf, **kw)
    b = mp2_magnetic.shielding(mf, tol=1.e-12, **kw)
    for k in ('total', 'scf', 'dia', 'para', 'corr', 'isotropic'):
        assert_allclose(a[k], b[k], atol=2.e-7, rtol=0)
    for k in ('scf', 'corr'):
        assert_allclose(a[k], a[k+'_dia']+a[k+'_para'], atol=1.e-12, rtol=0)
    assert_allclose(a['e_tot'], b['e_tot'], atol=1.e-10, rtol=0)


@pytest.mark.parametrize('gauge', ['giao', 'site'])
def test_rotational_convention(gauge):
    mf = ri.solve(system('water'), method='j')
    kw = dict(atoms=[1, 0], frozen=1, auxbasis=ri.PAIR)
    a = mp2_shielding.kernel(mf, origin=gauge, **kw)
    b = mp2_rotation.spin_rotation(mf, gauge='common' if gauge == 'site' else 'london', **kw)
    assert_allclose(a['total'], b['shielding'].swapaxes(1, 2), atol=1.e-11, rtol=0)
    if gauge == 'site':
        assert_allclose(a['dia'], b['shielding_dia'].swapaxes(1, 2), atol=1.e-11, rtol=0)
        assert_allclose(a['origin'], mf.mol.atom_coords()[kw['atoms']])


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos'])
@pytest.mark.parametrize('gauge', ['giao', 'common'])
def test_frame(model, gauge):
    method, auxbasis, os, ss = MODELS[model]
    m = system('water')
    q = Rotation.from_rotvec([.45, -.68, .9]).as_matrix()
    q[0] *= -1
    shift = np.array([.1, -.52, 1.2])
    other = m.set_geom_(m.atom_coords() @ q+shift, unit='Bohr', inplace=False)
    kw = dict(auxbasis=auxbasis, frozen=1, c_os=os, c_ss=ss)
    points = np.array([m.atom_coord(1), POINT])
    a = mp2_shielding.kernel(ri.solve(m, method=method), points=points,
                             origin='giao' if gauge == 'giao' else ORIGIN, **kw)
    mf = ri.solve(other, method=method)
    b = mp2_shielding.kernel(mf, points=points @ q+shift,
                             origin='giao' if gauge == 'giao' else ORIGIN @ q+shift, **kw)
    for key in ('total', 'scf', 'corr'):
        assert_allclose(b[key], q.T @ a[key] @ q, atol=3.e-7, rtol=0)

    # A London AO acquires a center-dependent constant phase on translation.
    # Its two partitions shift oppositely, even though the total is invariant.
    for prefix in ('scf_', 'corr_'):
        delta = 0.
        if gauge == 'giao':
            if prefix == 'scf_':
                dm = mf.make_rdm1()
            else:
                direction = np.eye(other.natm*3)[0].reshape(-1, 3)
                dm = mp2_density_motion.nuclear(mf, direction, correlation_only=True, **kw).density
            slices = other.aoslice_by_atom()
            centers = np.repeat(other.atom_coords(), slices[:, 3]-slices[:, 2], axis=0)
            phase = np.cross(shift, centers[None]-centers[:, None])
            delta = []
            for point in b['coords']:
                with other.with_rinv_origin(point):
                    op = other.intor_asymmetric('int1e_prinvxp', 3)
                delta.append(.5*nmr.PPM*np.einsum('ij,ijx,yij->xy', dm, phase, op))
            delta = np.array(delta)
            assert np.max(abs(delta)) > .01
        for term, sign in [('dia', 1.), ('para', -1.)]:
            key = prefix+term
            assert_allclose(b[key], q.T @ a[key] @ q+sign*delta, atol=3.e-7, rtol=0)


def test_nics():
    mf = ri.solve(system('peroxide'), method='exact')
    ring = [0, 2, 1, 3]
    h = [-1., 0., .85]
    x = mp2_shielding.nics(mf, ring, h, frozen=2)
    a = nmr.nics(mf, ring, h, tol=1.e-11)
    for k in ('tensor', 'iso', 'zz', 'in_plane'):
        assert_allclose(a[k], x['scf'][k], atol=1.e-8, rtol=0)
        assert_allclose(x[k], x['scf'][k]+x['corr'][k], atol=1.e-12, rtol=0)
    y = mp2_shielding.kernel(mf, points=x['coords'], frozen=2)
    assert_allclose(x['tensor'], -y['total'], atol=1.e-12, rtol=0)
    assert_allclose(3*x['iso'], x['zz']+2*x['in_plane'], atol=1.e-12, rtol=0)
    assert np.max(abs(x['corr']['zz'])) > 1.e-3


def test_validation():
    mf = ri.solve(system('water'), method='exact')
    for kw in (dict(origin='spin'), dict(points=POINT, atoms=[0]), dict(points=[0, np.inf, 1]),
               dict(atoms=[1.5]), dict(atoms=[True]), dict(atoms=[3]), dict(origin=[1, 2])):
        with pytest.raises(ValueError):
            mp2_shielding.kernel(mf, **kw)
    for ring in ([0, 1, 1], [], [0, 1], [1, 0, 2.1], [0, 2, 3]):
        with pytest.raises(ValueError):
            mp2_shielding.nics(mf, ring)
    for h in (np.nan, [], [[1.]]):
        with pytest.raises(ValueError):
            mp2_shielding.nics(mf, [0, 1, 2], h)
    with mf.mol.with_common_orig([3., 2., 1.]):
        e = mf.mol._env.copy()
        x = mp2_shielding.kernel(mf)
        assert x['origin'] is None
        assert np.array_equal(e, mf.mol._env)


def test_native_components():
    data = json.loads(native.DATA.read_text())
    assert len(data) == 20
    for name, message in native.ERRORS.items():
        assert not data[name]['normal'] and data[name]['diagnostic'] == message
    errors = native.compare(data)
    assert len(errors) == 17
    for key, row in errors.items():
        assert row['energy'] < 2.e-9
        for prefix in (['scf_'] if key.startswith('hf') else ['scf_', '']):
            assert row[prefix+'para'] < 3.e-7
            assert row[prefix+'sum'] < 1.e-10
            if key.endswith('-common'):
                assert row['origin'] < 5.1e-7
                assert row[prefix+'total'] > 7.7
                assert row[prefix+'transposed_dia'] < 3.e-7
                assert row[prefix+'transposed_total'] < 3.e-7
            else:
                assert row[prefix+'dia'] < 3.e-7
                assert row[prefix+'total'] < 3.e-7
                assert row[prefix+'transposed_total'] > .4


@pytest.mark.parametrize('gauge', ['giao', 'nuclear'])
def test_native_projection(gauge):
    from benchmarks.mp2_shielding import AXIS, SPIN

    row = check('ri', 'native', 1, gauge)
    assert row['scf'] < 5.e-6
    assert row['corr'] < 1.e-7
    data = json.loads(native.DATA.read_text())
    key = 'jk-london' if gauge == 'giao' else 'jk-common'
    for level in ('SCF', 'MP2'):
        ref = data[key][level]
        projected = AXIS @ np.asarray(ref['total'][ref['atoms'].index(1)]) @ SPIN
        terms = ['scf'] if level == 'SCF' else ['scf', 'corr']
        expected = sum(row[k+'_value'] for k in terms)
        swapped = sum(row[k+'_swapped'] for k in terms)
        if gauge == 'giao':
            assert abs(projected-expected) < 5.e-6
        else:
            assert abs(projected-swapped) < 3.e-7
            assert abs(projected-expected) > 1.5
