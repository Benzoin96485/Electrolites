"""Static MOIST radii and shared cavity response, independent of ORCA files."""
from dataclasses import FrozenInstanceError
import pickle

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.isodensity_orca import WATER, _direction
from electrolites import drop, moist, pressure
from electrolites.moist_radii import RadiiSet


def molecule():
    return gto.M(atom=WATER, basis='sto-3g', verbose=0)


def test_overrides_and_units():
    elems, atoms = {1: 1.45}, {1: 1.515}
    spec = RadiiSet('ORCA_RADII', scale_gauss=1.1, elements=elems, atoms=atoms)
    elems[1], atoms[1] = 3., 4.
    mol = molecule()
    reference = np.array([1.52*1.1, 1.515, 1.45])
    assert spec.element(1, unit='angstrom') == 1.45
    np.testing.assert_array_equal(spec.resolve(mol, unit='Angstrom'), reference)
    np.testing.assert_allclose(spec.resolve(mol), reference/.5291772083, rtol=0., atol=1.e-14)
    assert spec == pickle.loads(pickle.dumps(spec))
    assert hash(spec) == hash(pickle.loads(pickle.dumps(spec)))
    with pytest.raises(FrozenInstanceError):
        spec.atoms = ()


def test_table_conversions_and_exceptions():
    gauss, orca, bondi = RadiiSet(), RadiiSet('orca_radii'), RadiiSet('bondi')
    assert gauss.element(1) == pytest.approx(1.32/.5291772109044924, abs=1.e-14)
    assert orca.element(1) == pytest.approx(1.32/.5291772083, abs=1.e-14)
    assert gauss.element(1) != orca.element(1)
    for z, raw, b in [(3, 1.82, 1.81), (35, 1.85, 1.83), (38, 2.50, 2.49)]:
        assert gauss.element(z, unit='angstrom') == pytest.approx(1.2*raw)
        assert bondi.element(z, unit='angstrom') == b
    assert RadiiSet('d3').element(1, unit='angstrom') == 1.09155
    assert RadiiSet('smd').element(118, unit='angstrom') == 2.45
    assert RadiiSet('cpcm_radii').element(54, unit='angstrom') == 2.223
    assert RadiiSet('cpcm_radii').element(55, unit='angstrom') == 2.34
    assert RadiiSet('cosmo_radii').element(54, unit='angstrom') == 2.527


@pytest.mark.parametrize('name,z', [('d3', 95), ('cosmo_radii', 95), ('bondi', 30),
                                    ('bondi', 80), ('bondi', 89)])
def test_missing_value(name, z):
    with pytest.raises(ValueError, match=f'Z={z}'):
        RadiiSet(name).element(z)
    spec = RadiiSet(name, elements={z: 1.4})
    assert spec.element(z, unit='angstrom') == 1.4


def test_ecp_and_missing_atom():
    mol = gto.M(atom='I 0 0 0', basis='lanl2dz', ecp='lanl2dz', spin=1, verbose=0)
    assert mol.atom_charge(0) != 53
    assert RadiiSet('cpcm_radii').resolve(mol, unit='angstrom')[0] == 2.32
    mol = gto.M(atom='Zn 0 0 0; Zn 0 0 4', basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='Z=30'):
        RadiiSet('bondi', atoms={0: 1.81}).resolve(mol)
    np.testing.assert_array_equal(
        RadiiSet('bondi', atoms={0: 1.81, 1: 1.9}).resolve(mol, unit='angstrom'),
        [1.81, 1.9])


@pytest.mark.parametrize('kw', [
    dict(name='rahm'), dict(name=None), dict(scale_gauss=1.2),
    dict(name='orca_radii', scale_gauss=0.), dict(name='orca_radii', scale_gauss=True),
    dict(elements={0: 1.}), dict(elements={119: 1.}), dict(elements={True: 1.}),
    dict(elements={'H': 1.}), dict(elements={1: np.nan}), dict(elements={1: np.inf}),
    dict(elements={1: -1.}), dict(elements={1: True}), dict(elements=[1.]),
    dict(atoms={-1: 1.}), dict(atoms={1.5: 1.}), dict(atoms={2: 0.}),
])
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        RadiiSet(**kw)


def test_conflicting_inputs():
    mol = molecule()
    spec = RadiiSet(atoms={1: 1.42})
    with pytest.raises(ValueError, match='outside'):
        moist.Continuum(mol, radii_table=RadiiSet(atoms={3: 1.}))
    with pytest.raises(ValueError, match='unit'):
        spec.element(1, unit='nm')
    with pytest.raises(ValueError, match='resolved'):
        RadiiSet('orca_radii', scale_gauss=1.e308).resolve(mol)
    with pytest.raises(ValueError, match='vdw_scale'):
        moist.Continuum(mol, radii_table=spec, vdw_scale=1.3)
    with pytest.raises(ValueError, match='r_probe'):
        pressure.Pressure(mol, radii_table=spec, r_probe=.1)
    with pytest.raises(ValueError, match='radii_table'):
        moist.Continuum(mol, radii_table=spec, radii=lambda x: None)
    with pytest.raises(ValueError, match='geometry-dependent'):
        drop.for_molecule(mol, table=spec, radii=spec.resolve(mol))
    with pytest.raises(ValueError, match='one radius per element'):
        drop.for_molecule(mol, method='SWIG', table=spec)


@pytest.mark.parametrize('method', ['DROP', 'CFC-DROP', 'ISWIG', 'SWIG', 'ISODENSITY'])
def test_static_table_equivalence(method):
    mol = molecule()
    spec = RadiiSet('cpcm_radii', elements={1: 1.4})
    table = {8: 1.72/.5291772109044924, 1: 1.4/.5291772083}
    options = dict(method=method, points=110)
    if method == 'ISODENSITY':
        options['dm'] = scf.RHF(mol).run().make_rdm1()
    native = drop.for_molecule(mol, table=spec, **options)
    if method == 'ISWIG':
        assert native['cut_f'] == 1.e-10 and native['cut_a'] == 0.
        options.update(cut_a=0.)
    other = drop.for_molecule(mol, table=table, **options)
    for key in ('R_vdw', 'grid_coords', 'area', 'norm_vec', 'charge_exp', 'switch_fun'):
        np.testing.assert_allclose(native[key], other[key], atol=1.e-13, rtol=0.)


def test_pressure_sharing_and_invalidation():
    mol = molecule()
    spec = RadiiSet('bondi', atoms={1: 1.41}, elements={1: 1.5})
    wet = moist.attach(scf.RHF(mol), cavity='ISWIG', radii_table=spec, cut_a=.01,
                       lebedev_order=17)
    shared = pressure.attach(wet, pv=2., radii_table=RadiiSet(
        'bondi', elements={1: 1.5}, atoms={1: 1.41}))
    assert shared.with_pressure.radii_table is spec
    with pytest.raises(ValueError, match='radii_table'):
        pressure.attach(wet, pv=2., radii_table=RadiiSet('bondi'))
    load = shared.with_pressure.build()
    assert load.cut_a == .01
    np.testing.assert_array_equal(load.surface['R_J'], spec.resolve(mol))
    load.radii_table = RadiiSet()
    with pytest.raises(ValueError, match='stale'):
        load.volume_hessian()



@pytest.mark.parametrize('cavity', ['DROP', 'CFC-DROP', 'ISWIG'])
def test_scanner_response(cavity):
    mol = molecule()
    spec = RadiiSet('bondi', elements={8: 1.91}, atoms={1: 1.45})
    mf = moist.attach(scf.RHF(mol), 'IEF-PCM', 78.355, cavity=cavity,
                      radii_table=spec, lebedev_order=17, point_potential=True)
    if cavity == 'ISWIG':
        mf = pressure.attach(mf, pv=2., gostshyp=10.)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=200)
    assert mf.converged
    gradient = mf.nuc_grad_method().kernel()
    hessian = mf.Hessian().kernel()
    scan = mf.nuc_grad_method().as_scanner()
    direction = _direction()
    step = .002
    samples = []
    for i in (1, -1, 2, -2):
        other = mol.set_geom_(mol.atom_coords()+i*step*direction, unit='bohr', inplace=False)
        energy, grad = scan(other)
        assert scan.base.converged
        samples.append(np.r_[energy, grad.ravel()])
    p, m, pp, mm = samples
    numeric = (8.*(p-m)-pp+mm)/(12.*step)
    assert abs(numeric[0]-np.sum(gradient*direction)) < 1.e-8
    np.testing.assert_allclose(np.einsum('ijxy,jy->ix', hessian, direction),
                               numeric[1:].reshape(3, 3), atol=2.e-7, rtol=0.)
    np.testing.assert_array_equal(mf.with_solvent._host['atom_coords'], mol.atom_coords())
    np.testing.assert_array_equal(mf.with_solvent._host['R_J'], spec.resolve(mol))
    if cavity == 'ISWIG':
        np.testing.assert_array_equal(mf.with_pressure.surface['atom_coords'], mol.atom_coords())
        assert scan.base.with_pressure is not mf.with_pressure


def test_standalone_pressure_scan():
    mol = molecule()
    spec = RadiiSet('d3', atoms={0: 1.9})
    mf = pressure.attach(scf.RHF(mol), pv=2., radii_table=spec, lebedev_order=17)
    mf.run(conv_tol=1.e-12)
    assert mf.converged
    volume = mf.with_pressure.volume()
    scan = mf.as_scanner()
    other = mol.set_geom_(mol.atom_coords()+.02*_direction(), unit='bohr', inplace=False)
    scan(other)
    assert scan.converged and scan.with_pressure is not mf.with_pressure
    assert scan.with_pressure.radii_table == spec
    assert scan.with_pressure.volume() != pytest.approx(volume)
    assert mf.with_pressure.volume() == volume
    np.testing.assert_array_equal(mf.with_pressure.surface['atom_coords'], mol.atom_coords())
