"""Correlated valence spectra, complex determinant loops and field-free forces."""
from functools import partial

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, mp, scf
from pyscf.mp.dfmp2_native import DFRMP2

from benchmarks.mp2_ri_vcd import POINT, finite, ri
from electrolites import mp2_vcd
from test_magnetic_ecp import field_ecp
from test_mp2_ecp_magnetizability import cluster


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('gauge,method,aux,frozen', [
    ('common', 'exact', None, 0), ('london', 'exact', None, 1),
    ('london', 'j', ri.PAIR, 0), ('common', 'jk', ri.PAIR, 1)])
def test_finite(path, gauge, method, aux, frozen):
    mol = cluster()
    mf = ri.solve(mol, method=method)
    v = ri.direction(mol)
    result = mp2_vcd.tensors(mf, gauge=gauge, auxbasis=aux, frozen=frozen,
                             origin=POINT, ecp_path=path)
    assert result['velocity_convention'] == 'nonlocal' and result['ecp_path'] == path
    assert result['response_residual'] < 1.e-10
    integrated = partial(field_ecp, path=path, nrad=72, nang=170)
    a, b = [finite(mf, method, frozen, gauge, POINT, v, h, seed,
                   auxbasis=aux, field_ecp=integrated)
            for h, seed in ((.002, 123), (.001, 483))]
    targets = np.split((4*b-a)/3, 3)
    for key, expected in zip(('aat', 'apt_expectation', 'apt_velocity'), targets, strict=True):
        actual = np.einsum('aiy,ai->y', result[key], v)
        print(path, gauge, method, frozen, key, abs(actual-expected).max())
        assert_allclose(actual, expected, rtol=0, atol=1.e-7)


@pytest.mark.parametrize('method,aux,frozen', [('exact', None, 0), ('exact', ri.PAIR, 1),
                                                ('j', ri.PAIR, 0), ('jk', ri.PAIR, 1)])
def test_energy(method, aux, frozen):
    """Independent mixed nuclear and electric derivatives of PySCF MP2 energies."""
    m = cluster()
    mf = ri.solve(m, method=method)
    opts = dict(gauge='london', ecp_path='center', auxbasis=aux, frozen=frozen)
    calc = mp2_vcd.kernel(mf, **opts)
    v = ri.direction(m)
    u = POINT/np.linalg.norm(POINT)
    actual = [np.sum(calc['gradient']*v),
              np.einsum('abij,ai,bj->', calc['hessian'], v, v),
              np.einsum('aij,ai,j->', calc['apt'], v, u)]
    assert abs(calc['hessian'].sum(0)).max() < 1.e-8
    assert_allclose(calc['apt'].sum(0), 0., atol=1.e-8)
    assert_allclose(calc['apt_expectation'].sum(0), 0., atol=1.e-8)

    def energy(q, field):
        mol = m.set_geom_(m.atom_coords()+q*v, unit='Bohr', inplace=False)
        dip = np.einsum('x,xpq->pq', u, mol.intor('int1e_r', comp=3))
        h = scf.hf.get_hcore(mol)+field*dip
        obj = ri.solve(mol, method=method, hcore=h, seed=mf.make_rdm1())
        el = obj.e_tot-field*mol.atom_charges() @ mol.atom_coords() @ u
        if aux is None:
            return el+mp.MP2(obj, frozen=frozen).run().e_corr
        with DFRMP2(obj, frozen=frozen, auxbasis=aux) as pt:
            return el+pt.kernel()

    zero = energy(0., 0.)
    assert abs(zero-mf.e_tot-calc['e_corr']) < 1.e-10

    def finite_difference(h):
        a, b = energy(h, 0.), energy(-h, 0.)
        cross = sum(i*j*energy(h*i, h*j) for i in (1, -1) for j in (1, -1))
        return np.array([(a-b)/(2*h), (a+b-2*zero)/h**2, -cross/(4*h**2)])

    ref = (4*finite_difference(.0015)-finite_difference(.003))/3
    print(method, aux, frozen, 'energy', abs(actual-ref))
    assert_allclose(actual, ref, rtol=0, atol=1.e-7)


@pytest.mark.parametrize('method,aux,frozen', [('exact', None, 0), ('jk', ri.PAIR, 1)])
@pytest.mark.parametrize('gauge,key,spectrum', [('london', 'apt_expectation', 'expectation'),
                                               ('common', 'apt_velocity', 'velocity')])
def test_origin_and_mirror(method, aux, frozen, gauge, key, spectrum):
    m = cluster()
    mf = ri.solve(m, method=method)
    mirror = m.set_geom_(-m.atom_coords(), unit='bohr', inplace=False)
    inv = ri.solve(mirror, method=method)
    opts = dict(gauge=gauge, auxbasis=aux, frozen=frozen)
    env = m._env.copy()
    a = mp2_vcd.kernel(mf, ecp_path='center', **opts)
    np.testing.assert_array_equal(m._env, env)
    other = mp2_vcd.tensors(mf, ecp_path='straight', **opts)
    assert abs(a['aat']-other['aat']).max() > 1.e-4
    for k in ('apt', 'apt_expectation', 'apt_velocity', 'gradient'):
        assert_allclose(other[k], a[k], atol=1.e-10, rtol=0)
    b = mp2_vcd.kernel(mf, a['hessian'], origin=POINT, ecp_path='center', **opts)
    assert_allclose(b['aat'], a['aat']-.25*np.cross(POINT, a[key]), atol=2.e-9, rtol=0.)
    c = mp2_vcd.kernel(inv, a['hessian'], ecp_path='center', **opts)
    assert_allclose(c['aat'], -a['aat'], atol=2.e-9, rtol=0.)
    for y, sign in [(b, 1), (c, -1)]:
        assert_allclose(y[spectrum]['rotatory_strength'], sign*a[spectrum]['rotatory_strength'],
                        rtol=1.e-9, atol=2.e-6)
        if gauge == 'common':
            assert_allclose(y['rotatory_strength_lgoi'], sign*a['rotatory_strength_lgoi'],
                            rtol=1.e-9, atol=2.e-6)


def test_guards():
    mf = ri.solve(cluster(), method='exact')
    with pytest.raises(NotImplementedError, match='ecp_path'):
        mp2_vcd.tensors(mf)
    with pytest.raises(ValueError, match='ecp_path'):
        mp2_vcd.kernel(mf, gauge='london', ecp_path='guess')
    with pytest.raises(ValueError, match='requires a scalar'):
        mp2_vcd.tensors(ri.solve(ri.molecule('water'), method='exact'), ecp_path='straight')
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        mp2_vcd.tensors(mf, ecp_path='center')


def test_two_centers_and_local_potential():
    from test_magnetic_ecp import LOCAL, CHANNELS, SMALL

    for local in (True, False):
        atom = [('Li' if i < 2 else 'H', x) for i, x in enumerate(cluster().atom_coords())]
        m = gto.M(atom=atom, unit='bohr', basis={'Li': SMALL, 'H': SMALL},
                  ecp={'Li': [2, [LOCAL] if local else [LOCAL]+CHANNELS]}, verbose=0)
        mf = ri.solve(m, method='exact')
        a, b = [mp2_vcd.kernel(mf, gauge='london', ecp_path=p) for p in ('center', 'straight')]
        for key in ('apt', 'apt_velocity', 'gradient', 'hessian'):
            assert_allclose(a[key], b[key], atol=2.e-10, rtol=0.)
        assert abs(a['hessian'].sum(0)).max() < 2.e-9
        delta = abs(a['aat']-b['aat']).max()
        assert delta < 1.e-10 if local else delta > 1.e-4


def test_native_vcd_diagnostics():
    import json
    from benchmarks import mp2_ecp_vcd as study

    rows = json.loads(study.DATA.read_text())
    assert set(rows) == dict(study.inputs()).keys()
    for key, deck in study.inputs():
        row = rows[key]
        assert row['input'] == deck and not row['vcd']
        if 'doVCD' in deck:
            assert row['status'] == 25
            assert row['diagnostic'] == study.native.REJECTIONS[key.split('-')[1]]
        else:
            assert row['status'] == 0 and row['atoms'][1] == 'Te'
            assert np.asarray(row['apt']).shape == (12, 3)
            assert len(row['hessian_upper']) == len(row['frequency']) == 12
    assert abs(rows['teoh-num1']['energy']-rows['teoh-num2']['energy']) < 1.e-9
