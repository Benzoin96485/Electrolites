"""Thermochemistry of separately optimized MOIST and gas phases."""
import numpy as np
import pytest
from scipy import constants
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.hessian import thermo

from electrolites import moist, moist_thermo as mt

WATER = 'O 0 0 0; H 0 .75 .58; H 0 -.75 .58'
KT = constants.k/constants.physical_constants['Hartree energy'][0]


def molecule(atoms=WATER, spin=0):
    return gto.M(atom=atoms, basis='sto-3g', spin=spin, verbose=0)


@pytest.mark.parametrize('atoms,spin,freq', [
    (WATER, 0, [13., 1334., 3200.]),
    ('N 0 0 0; H 0 .80 .61; H 0 -.80 .61', 1, [333., 1670., 3810.]),
    ('F 0 0 0; H 0 0 .90', 0, [4030.]),
    ('O 0 0 -1.14; C 0 0 0; O 0 0 1.14', 0, [680., 680., 1320., 2290.]),
])
def test_rrho_against_pyscf(atoms, spin, freq):
    mol = molecule(atoms, spin)
    mf = scf.UHF(mol)
    mf.e_tot = -33.
    au2hz = np.sqrt(nist.HARTREE2J/(nist.ATOMIC_MASS*nist.BOHR_SI**2))/(2*np.pi)
    ref = thermo.thermo(mf, np.array(freq)*100.*constants.c/au2hz,
                        temperature=342., pressure=2.35*constants.atm)
    r = mt.thermochemistry(mol, freq, temperature=342., pressure=2.35, quasi_rrho=False)
    assert r['symmetry_number'] == ref['sym_number'][0]
    for part in ('vib', 'rot', 'trans', 'elec'):
        assert r['ts_'+part] == pytest.approx(ref['S_'+part][0]*342., abs=1.e-8)
    assert r['zpe'] == pytest.approx(ref['ZPE'][0], abs=1.e-8)
    assert r['enthalpy'] == pytest.approx(ref['H_tot'][0]-mf.e_tot, abs=1.e-8)
    assert r['gibbs'] == pytest.approx(ref['G_tot'][0]-mf.e_tot, abs=1.e-8)


def test_proper_rotations_and_isotopes():
    mol = molecule('C 0 0 0;H 1 1 1;H 1 -1 -1;H -1 1 -1;H -1 -1 1')
    f = np.arange(9)+900.
    for masses, number in [(None, 12), ([12, 1, 2, 1, 1], 3), ([12, 1, 2, 2, 1], 2)]:
        assert mt.thermochemistry(mol, f, mass=masses)['symmetry_number'] == number
    linear = molecule('H 0 0 0;H 1 1 1')
    assert mt.thermochemistry(linear, [4100.])['symmetry_number'] == 2
    assert mt.thermochemistry(linear, [4100.], mass=[1., 2.])['symmetry_number'] == 1


def test_qrrho_reference_and_mode_selection():
    mol = molecule()
    r = mt.thermochemistry(mol, [-25., .99, 75.], reference_frequency=75.)
    rr = mt.thermochemistry(mol, [-25., .99, 75.], quasi_rrho=False)
    assert r['mode_index'].tolist() == [2]
    assert r['imaginary'].tolist() == [-25.]
    assert r['weight'].tolist() == [.5]
    for part in ('zpe', 'u_vib', 'enthalpy', 'ts_rot', 'ts_trans'):
        assert r[part] == rr[part]
    hz = 75.*100*constants.c
    mu = constants.h/(8*np.pi**2*hz)
    mean = r['inertia'].mean()
    qrot = np.sqrt(8*np.pi**3*constants.k*298.15*(mu*mean/(mu+mean)))/constants.h
    assert r['ts_vib'] == pytest.approx((rr['ts_vib']+KT*298.15*(.5+np.log(qrot)))*.5)
    none = mt.thermochemistry(mol, [-25., .99, 75.], cutoff=100.)
    assert none['zpe'] == none['u_vib'] == none['ts_vib'] == 0.
    cold = mt.thermochemistry(mol, [1., 100., 4000.], temperature=.1, quasi_rrho=False)
    assert np.isfinite(cold['gibbs']) and len(cold['frequency']) == 3


def test_two_phases_same_standard_state():
    mol = molecule()
    freq = [500., 1000., 2500.]
    r = mt.from_frequencies(mol, mol, freq, freq, e_gas=-10., e_solution=-10.01,
                            temperature=[260., 355.], pressure=[.4, 3.], symmetry_number=(2, 1))
    assert [(s['temperature'], s['pressure']) for s in r['states']] == [
        (260., .4), (260., 3.), (355., .4), (355., 3.)]
    assert r['dgsolv_T'] == r['states'][0]['dgsolv_T']
    for s in r['states']:
        correction = -KT*s['temperature']*np.log(2.)
        assert s['thermal'] == pytest.approx(correction, abs=1.e-15)
        assert s['dgsolv_T'] == pytest.approx(-.01+correction, abs=2.e-15)
        assert s['g_solution']-s['g_gas'] == pytest.approx(s['dgsolv_T'], abs=3.e-15)
    assert r['states'][1]['g_gas']-r['g_gas'] == pytest.approx(KT*260.*np.log(3./.4))


def test_signed_hessian_modes_and_mass():
    mol = molecule('H 0 0 0;H 0 0 .75')
    h = np.zeros((6, 6))
    h[2::3, 2::3] = [[.4, -.4], [-.4, .4]]
    def pair(mass):
        return mt.from_hessians(mol, mol, h, -h, e_gas=-1., e_solution=-1.1, mass=mass)
    light = pair([1., 1.])
    heavy = pair([2., 2.])
    assert light['gas']['zpe'] == pytest.approx(np.sqrt(2.)*heavy['gas']['zpe'])
    assert light['solution']['frequency'].size == 0
    assert light['solution']['imaginary'] == pytest.approx(-light['gas']['frequency'])
    assert light['hessian_asymmetry'] == (0., 0.)


@pytest.mark.parametrize('settings', [
    {'temperature': []}, {'pressure': [2., np.nan]}, {'pressure': 0}, {'cutoff': -.1},
    {'reference_frequency': 0.}, {'symmetry_number': (0, 1)}, {'symmetry_number': [2]},
    {'mass': [1., 1.]}, {'mass': [16., 0., 1.]}, {'quasi_rrho': 'False'}])
def test_bad_options(settings):
    mol = molecule()
    with pytest.raises(ValueError):
        mt.from_frequencies(mol, mol, [1., 2., 3.], [1., 2., 3.],
                            e_gas=-1., e_solution=-1., **settings)


def test_incompatible_inputs():
    mol = molecule()
    mf = scf.RHF(mol)
    with pytest.raises(ValueError, match='same nuclei'):
        mt.from_frequencies(mol, molecule('H 0 0 0;H 0 0 .75'), [1., 2., 3.], [1.],
                            e_gas=-1., e_solution=-1.)
    with pytest.raises(ValueError, match='3 signed'):
        mt.thermochemistry(mol, np.zeros(9))
    with pytest.raises(ValueError, match='finite'):
        mt.thermochemistry(mol, [np.inf, 100., 200.])
    with pytest.raises(ValueError, match='vacuum'):
        mt.kernel(mf, mf)
    with pytest.raises(ValueError, match='converge'):
        mt.kernel(mf, moist.attach(mf.copy()))
    for flag in (True, {}):
        with pytest.raises(ValueError, match='optimize'):
            moist.gsolv(mf, thermal=flag)
    with pytest.raises(ValueError, match='temperature'):
        moist.gsolv(mf, optimize=True, thermal={'temperature': -1.})
    with pytest.raises(ValueError, match='dictionary'):
        moist.gsolv(mf, optimize=True, thermal='yes')


def test_independent_density_fits_and_ks_grids():
    pytest.importorskip('geometric')
    from pyscf import dft

    def rks(mol):
        mf = dft.RKS(mol, xc='pbe').density_fit(auxbasis='def2-universal-jkfit')
        mf.small_rho_cutoff = 0.
        mf.grids.level = 1
        mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-7
        return mf

    source = rks(molecule('O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'))
    cfg = dict(cavity='ISWIG', lebedev_order=9)
    result = moist.gsolv(source, optimize=True, thermal=True, **cfg)
    gas, wet = result['gas'], result['solution']
    scanner = wet.as_scanner()
    scanner.reset(source.mol)
    for key in ('grids', 'with_df'):
        objects = (source, gas, wet, scanner)
        assert len({id(getattr(m, key)) for m in objects}) == len(objects)
        for m in objects:
            np.testing.assert_allclose(getattr(m, key).mol.atom_coords(), m.mol.atom_coords())
    independent = mt.kernel(rks(gas.mol).run(), moist.attach(rks(wet.mol), **cfg).run())
    for phase in ('gas', 'solution'):
        np.testing.assert_allclose(result['thermochemistry'][phase]['frequency'],
                                   independent[phase]['frequency'], atol=.001, rtol=0.)
    assert result['thermal'] == pytest.approx(independent['thermal'], abs=3.e-9)


@pytest.mark.parametrize('spin', [0, 1])
def test_gas_grid_and_fit_derivatives(spin):
    """Fresh DFT quadratures and density fits at every displacement."""
    from pyscf import dft

    mol = molecule(('N' if spin else 'O')+' 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', spin)

    def build(m):
        ks = dft.UKS if spin else dft.RKS
        obj = ks(m, xc='pbe').density_fit(auxbasis='def2-universal-jkfit')
        obj.grids.level = 1
        obj.small_rho_cutoff = 0.
        obj.run(conv_tol=1.e-13, conv_tol_grad=2.e-9, max_cycle=250)
        assert obj.converged
        return obj

    direction = np.arange(9, dtype=float).reshape(3, 3)**2
    direction -= direction.mean(axis=0)
    direction /= np.linalg.norm(direction)
    step = .003

    def gradient(k):
        moved = mol.set_geom_(mol.atom_coords()+k*step*direction, unit='bohr', inplace=False)
        driver = build(moved).nuc_grad_method()
        driver.grid_response = True
        return driver.kernel()

    h = mt._gas_hessian(build(mol))
    ref = (gradient(-2)-8*gradient(-1)+8*gradient(1)-gradient(2))/(12*step)
    assert abs(h.sum(axis=0)).max() < 1.e-8
    np.testing.assert_allclose(np.einsum('abij,bj->ai', h, direction), ref, atol=1.e-7, rtol=0.)
