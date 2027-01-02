"""Scalar ECP London tensors against independent finite fields and native spectra."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from scipy.spatial.transform import Rotation

from benchmarks import vcd_ecp as native
from electrolites import _magnetic_ecp, _vcd, vibrations
import test_magnetizability as magnetic
from test_magnetic_ecp import field_ecp, molecule
from test_vcd_response import _occupied, _overlap, _solve


def _directional(mf, xc, surface, direction, step):
    """London determinant loop with explicit angular ECP projection in the field."""
    mol = mf.mol
    field = step*magnetic.N
    ket = _occupied(magnetic.Field(mf, field, True).dm, mol.nelec)
    dipoles, loop = [], []
    for sign in (1, -1):
        xyz = mol.atom_coords()+sign*step*direction
        other = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        dm = _solve(other, xc, surface, ref=mf, moving=True).make_rdm1()
        bra = _occupied([.5*dm]*2 if dm.ndim == 2 else dm, mol.nelec)
        dipoles.append(scf.hf.dip_moment(other, dm, unit='AU', verbose=0))
        matrix = _overlap(other, mol, field)
        loop.append(np.prod([np.linalg.det(a.T @ matrix @ b) for a, b in zip(bra, ket)]))
    # Time reversal supplies the two overlaps at -B. A common ket phase
    # cancels between +/- R and each bra phase cancels around the loop.
    ratio = loop[0]/loop[1]
    electronic = np.angle(ratio/ratio.conj())/(4*step**2)
    nuc = .25*mol.atom_charges() @ np.cross(mol.atom_coords(), direction) @ magnetic.N
    return electronic+nuc, (dipoles[0]-dipoles[1])/(2*step)


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('spin,xc,surface', [(0, None, None), (1, 'pbe0', None),
                                             (0, None, 'ISWIG'), (1, 'pbe0', 'SWIG')])
def test_complex_field(path, spin, xc, surface, monkeypatch):
    mol = molecule(small=True, spin=spin)
    mf = _solve(mol, xc, surface)
    env = mol._env.copy()
    density = mf.make_rdm1().copy()
    driver = type(mf.nuc_grad_method())
    options = dict(ecp_path=path, grid_response=True)
    result = vibrations.vcd_tensors(mf, **options)
    direct, h = _vcd.response(mf, True, 1.e-10, 80, **options)
    np.testing.assert_array_equal(mol._env, env)
    np.testing.assert_array_equal(mf.make_rdm1(), density)
    assert type(mf.nuc_grad_method()) == driver
    assert result['backend'] == 'cpu' and result['ecp_path'] == path
    assert result['response_residual'] < 1.e-8 and direct['magnetic_residual'] < 1.e-8
    assert_allclose(direct['aat'], result['aat'], atol=1.e-8, rtol=0)
    assert_allclose(direct['apt'], result['apt'], atol=1.e-8, rtol=0)
    assert abs(h.sum(axis=0)).max() < 5.e-8

    bare = magnetic._london

    def london(mol, b, *args, **kwargs):
        s, h, g, *pot = bare(mol, b, *args, **kwargs)
        return s, h+field_ecp(mol, b, path), g, *pot

    monkeypatch.setattr(magnetic, '_london', london)
    direction = np.random.default_rng(8162).normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)
    axial = np.einsum('axy,ax,y', result['aat'], direction, magnetic.N)
    polar = np.einsum('axy,ax->y', result['apt'], direction)
    # Larger than the SCF noise floor of the complex-field solver.
    values = [_directional(mf, xc, surface, direction, step) for step in (.008, .004)]
    a, p = ((4*x-y)/3 for y, x in zip(*values))
    print(path, spin, xc, surface, 'max', abs(a-axial), abs(p-polar).max())
    assert abs(a-axial) < 1.e-7
    assert_allclose(p, polar, atol=1.e-7, rtol=0)


@pytest.mark.parametrize('path', ['center', 'straight'])
def test_frame_and_translation(path):
    mol = molecule(small=True, spin=1)
    transform = -Rotation.from_rotvec([.41, -.13, .3]).as_matrix()
    shift = np.array([.83, -.42, .71])
    moved = mol.set_geom_(mol.atom_coords() @ transform.T+shift, unit='Bohr', inplace=False)
    left, right = [vibrations.vcd_tensors(_solve(m, None, None), ecp_path=path)
                   for m in (mol, moved)]
    apt = transform @ left['apt'] @ transform.T
    aat = -transform @ left['aat'] @ transform.T+.25*np.cross(shift, apt)
    assert_allclose(right['apt'], apt, atol=1.e-8, rtol=0.)
    assert_allclose(right['aat'], aat, atol=1.e-8, rtol=0.)


def test_paths_and_guards():
    for local in (True, False):
        mf = _solve(molecule(local=local, small=True, spin=1), None, None)
        left, right = [vibrations.vcd_tensors(mf, ecp_path=p) for p in ('center', 'straight')]
        delta = abs(left['aat']-right['aat']).max()
        assert delta < 1.e-9 if local else delta > 1.e-4
        assert_allclose(left['apt'], right['apt'], atol=1.e-9, rtol=0)
    with pytest.raises(NotImplementedError, match='ecp_path'):
        vibrations.vcd(mf)
    with pytest.raises(ValueError, match='ecp_path'):
        vibrations.vcd(mf, ecp_path='auto')
    with pytest.raises(NotImplementedError, match='fitting'):
        vibrations.vcd(mf.density_fit().run(), ecp_path='straight')
    with pytest.raises(ValueError, match='requires'):
        vibrations.vcd(scf.RHF(gto.M(atom='He 0 0 0', verbose=0)), ecp_path='center')
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        vibrations.vcd(mf, ecp_path='center')


@pytest.mark.parametrize('path', ['center', 'straight'])
def test_first_order_only(path):
    for cart in (False, True):
        mol = molecule(cart=cart)
        first, extra = _magnetic_ecp.derivatives(mol, None, path)
        both, _ = _magnetic_ecp.derivatives(mol, np.eye(mol.nao), path)
        assert extra is None
        assert_allclose(first, both, atol=1.e-12, rtol=0)


def test_native_decks():
    archive = json.loads(native.DATA.read_text())
    assert archive['version'] == 'ORCA 7.0.0'
    rows = archive['cases']
    assert set(rows) == set(native.CASES)
    for _, name, text in native.tasks():
        assert rows[name]['input'] == text
    assert_allclose(rows['teoh']['rotatory_strength'], -np.asarray(rows['mirror']['rotatory_strength']))
    assert_allclose(rows['teoh']['ir_intensity'], rows['mirror']['ir_intensity'])


@pytest.mark.parametrize('name', ['teoh', 'ion'])
def test_native_intensities(name):
    row = json.loads(native.DATA.read_text())['cases'][name]
    result = native.measure(row)
    center, straight = result['center'], result['straight']
    assert abs(result['energy']) < 1.e-8
    assert center['apt'] < 3.e-7 and center['ir'] < 6.e-5
    assert center['frequency'] < 3.e-4 and center['sign_changes'] == 0
    assert center['strength'] < .0065*max(abs(np.array(row['rotatory_strength'])))+.005
    assert center['diagnostic'] < .007 and straight['diagnostic'] > .1
