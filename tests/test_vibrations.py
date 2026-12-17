"""ORCA spectra and independent nuclear displacements for equilibrium C-PCM."""
import json

import numpy as np
import pytest
from pyscf import gto, scf
from scipy.spatial.transform import Rotation

from benchmarks.vibrations import DATA, cartesian, compare_nrvs, inputs, scf_driver
from electrolites import vibrations as vib
from electrolites._polar_response import susceptibility

CASES = json.loads(DATA.read_text())['cases']


@pytest.mark.parametrize('name', [n for n, row in CASES.items() if 'lines' in row])
def test_orca_nrvs(name):
    errors = compare_nrvs(CASES[name])
    # Line frequencies have two decimal places in orca_vib.
    assert errors['frequency'] < 2e-4 and errors['line_frequency'] < .0052
    assert errors['composition'] < 6e-7 and errors['recoilless'] < 2e-6
    assert errors['pvdos'] < 3e-5 and errors['lines'] < 5e-6


def test_isotope_and_beam():
    mol, h, mass = inputs(CASES['fecl2'])
    iso = 56.935395
    powder = vib.nrvs(mol, h, mass=mass, isotope_mass=iso)
    # The antisymmetric stretch moves iron against both chlorides.
    part = 2*mass[1]/(iso+2*mass[1])
    np.testing.assert_allclose(powder['composition'][:, 0], [part, part, 0, part], atol=1e-8)
    assert powder['isotope_frequencies'][-1, 0] < powder['frequency'][-1]
    axis = vib.nrvs(mol, h, mass=mass, direction=[0, 0, -3])
    np.testing.assert_allclose(axis['pvdos'][:, 0], [0, 0, 0, part], atol=1e-8)
    x = part*15.8/axis['frequency'][-1]
    assert axis['recoilless'][0] == pytest.approx(np.exp(-x))
    assert axis['one_phonon'][-1, 0] == pytest.approx(np.exp(-x)*x)
    assert axis['two_phonon'][-1, 0] == pytest.approx(np.exp(-x)*x**2/2)
    assert not np.array_equal(axis['one_phonon'], powder['one_phonon'])


def test_multiple_sites_and_imaginary():
    mol, h, mass = inputs(CASES['fe2o'])
    both = vib.nrvs(mol, h, mass=mass, atoms=[2, 0])
    assert both['all_frequencies'][0] < 0
    assert (both['frequency'] > 0).all() and (both['pairs'] > 0).all()
    for col, site in enumerate([2, 0]):
        one = vib.nrvs(mol, h, mass=mass, atoms=[site])
        for key in ('composition', 'pvdos', 'one_phonon', 'two_phonon', 'isotope_frequencies'):
            np.testing.assert_allclose(both[key][:, col], one[key][:, 0])
    np.testing.assert_array_equal(mass, CASES['fe2o']['mass'])


def test_rotation_and_broadening():
    mol, h, mass = inputs(CASES['fecl3'])
    r = Rotation.from_rotvec([-.54, .28, .41]).as_matrix()
    u = np.array([.12, -.56, .31])
    rot = mol.set_geom_(mol.atom_coords() @ r.T, unit='Bohr', inplace=False)
    hr = np.einsum('ijxy,ax,by->ijab', h.reshape(4, 3, 4, 3).transpose(0, 2, 1, 3), r, r)
    for beam in (None, u):
        a = vib.nrvs(mol, h, mass=mass, direction=beam)
        b = vib.nrvs(rot, hr, mass=mass, direction=None if beam is None else r@beam)
        for key in ('pvdos', 'one_phonon', 'two_phonon', 'recoilless'):
            np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
    grid = np.arange(-100, 1200, .2)
    spec = vib.broaden(a['two_frequency'], a['two_phonon'], grid, 12.)
    np.testing.assert_allclose(spec.sum(axis=0)*.2, a['two_phonon'].sum(axis=0), atol=1e-14)


@pytest.mark.parametrize('name', [n for n, row in CASES.items() if 'derivative' in row])
def test_orca_raman_projection(name):
    row = CASES[name]
    mol, h, mass = inputs(row)
    result = vib.raman_modes(mol, h, cartesian(row), mass=mass, laser_nm=532.)
    np.testing.assert_allclose(result['frequency'], row['frequency'][6:], atol=3e-4, rtol=0)
    np.testing.assert_allclose(result['activity'], row['activity'], atol=6e-6, rtol=0)
    np.testing.assert_allclose(result['depolarization'], row['depolarization'], atol=6e-7, rtol=0)
    assert np.all(result['stokes'] >= 0) and np.any(result['stokes'] > 0)


def test_raman_isotopes_and_inactive_modes():
    row = CASES['h2o-rhf-cpcm']
    mol, h, mass = inputs(row)
    a = vib.raman_modes(mol, h, cartesian(row), mass=mass)
    b = vib.raman_modes(mol, h, cartesian(row), mass=mass*[1, 2, 2])
    assert np.all(b['frequency'] < a['frequency'])
    d = vib.raman_modes(mol, h, 0*cartesian(row), laser_nm=1064.)
    for key in ('activity', 'depolarization', 'stokes'):
        np.testing.assert_array_equal(d[key], 0.)


def _alpha(mol, row):
    # New cavity and SCF for each independent displacement. Use PySCF's
    # unmodified solvent response and AO kernel, with no field gradients.
    mf = scf_driver(row, mol, order=11, level=0)
    assert mf.converged
    mf.with_solvent.equilibrium_solvation = True
    r = mol.intor_symmetric('int1e_r', comp=3)
    return susceptibility(mf, r, np, 1e-11, 80)[0]


@pytest.mark.parametrize('name', ['h2o-rhf-cpcm', 'nh2-uhf-cpcm', 'h2o-pbe0-cpcm', 'nh2-pbe0-cpcm'])
def test_displaced_alpha(name):
    row = CASES[name]
    mol, h, mass = inputs(row)
    mf = scf_driver(row, mol, order=11, level=0)
    energy = mf.e_tot
    dm = mf.make_rdm1().copy()
    q = mf.with_solvent._intermediates['q'].copy()
    result = vib.raman(mf, hessian=h, mass=mass)
    assert result['backend'] == 'cpu' and len(result['cycles']) == 25
    assert result['residual'] <= 2e-11
    assert not mf.with_solvent.equilibrium_solvation and mf.converged and mf.e_tot == energy
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    np.testing.assert_array_equal(mf.with_solvent._intermediates['q'], q)
    da = result['derivative']
    np.testing.assert_allclose(da.sum(axis=0), 0, atol=2e-6)
    step = .001
    direction = np.array([[.11, -.23, .42], [.18, -.29, -.11], [-.17, .22, .07]])
    values = []
    for sign in (1, -1):
        pos = mol.atom_coords()+sign*step*direction
        values.append(_alpha(mol.set_geom_(pos, unit='Bohr', inplace=False), row))
    expected = (values[0]-values[1])/(2*step)
    np.testing.assert_allclose(np.einsum('ad,adxy->xy', direction, da), expected, atol=2e-5, rtol=0)


def test_native_hessian():
    mol = gto.M(atom='H 0 0 0; F 0 0 .92', basis='sto3g', verbose=0)
    mf = scf.RHF(mol).PCM()
    mf.with_solvent.lebedev_order = 11
    mf.run(conv_tol=1e-12)
    result = vib.raman(mf, extrapolate=False)
    assert len(result['cycles']) == 13
    assert result['frequency'].shape == (1,) and result['frequency'][0] > 0
    assert result['activity'][0] > 0


def test_boundaries():
    mol, h, mass = inputs(CASES['fe2o'])
    for kwargs in [dict(atoms=[]), dict(atoms=[1]), dict(atoms=[0, 0]), dict(direction=[0]*3),
                   dict(mass=[1, 2]), dict(isotope_mass=0), dict(recoil=np.inf)]:
        with pytest.raises(ValueError):
            vib.nrvs(mol, h, **kwargs)
    with pytest.raises(ValueError, match='symmetric'):
        vib.nrvs(mol, np.triu(h))
    with pytest.raises(ValueError):
        vib.broaden([1], [1], [2, 1], 1.)
    mol, h, mass = inputs(CASES['h2o-rhf-cpcm'])
    mf = scf.RHF(mol).PCM()
    with pytest.raises(ValueError, match='converge'):
        vib.raman_derivative(mf)
    mf.with_solvent.lebedev_order = 11
    mf.run()
    with pytest.raises(ValueError):
        vib.raman_derivative(mf, step=0.)
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='C-PCM'):
        vib.raman_derivative(mf)
    mf.with_solvent.frozen = False
    mf.with_solvent.method = 'IEF-PCM'
    with pytest.raises(NotImplementedError, match='C-PCM'):
        vib.raman_derivative(mf)


def test_quadrature_asymmetry():
    row = CASES['h2o-pbe0-cpcm']
    mol, h, mass = inputs(row)
    h[0, 2] += 8e-6
    raw = vib.raman_modes(mol, h, cartesian(row), mass=mass)
    sym = vib.raman_modes(mol, (h+h.T)*.5, cartesian(row), mass=mass)
    assert raw['hessian_asymmetry'] == pytest.approx(8e-6)
    np.testing.assert_allclose(raw['activity'], sym['activity'], atol=1e-10)


@pytest.mark.parametrize('bounded', [True, False])
def test_fixed_cavity(bounded):
    from electrolites import _raman

    row = CASES['nh2-uhf-cpcm']
    mol, _, _ = inputs(row)
    mf = scf_driver(row, mol, order=11)
    pcm = _raman.reference(mf).with_solvent
    if bounded:
        mol.max_memory = .01
    _raman._fixed_cavity(pcm, np)
    assert ('_get_v' in vars(pcm)) == (not bounded)
    dm = mf.make_rdm1()
    trial = dm.copy()
    trial[0] *= .98
    energy, potential = pcm.kernel(trial)
    e0, v0 = mf.with_solvent.kernel(trial)
    assert abs(energy-e0) < 2e-12
    np.testing.assert_allclose(potential, v0, atol=2e-12, rtol=0)
    np.testing.assert_allclose(pcm._B_dot_x(dm), mf.with_solvent._B_dot_x(dm), atol=2e-12, rtol=0)


def test_vacuum_field_raman():
    row = CASES['h2o-rhf-gas']
    mol, _, _ = inputs(row)
    da = vib.raman_derivative(scf_driver(row, mol))
    np.testing.assert_allclose(da, cartesian(row), atol=5e-6, rtol=0)
