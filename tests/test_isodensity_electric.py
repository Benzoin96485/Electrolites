"""Independent SCF and field checks of a density-dependent cavity."""
from copy import copy

import numpy as np
from pyscf import gto, scf
import pytest

from benchmarks.isodensity_hessian import _case, WATER, RADICAL
from electrolites import isodensity_electric as electric, isodensity_hessian as iso
from electrolites import moist, multipole


def molecule(spin):
    return gto.M(atom=RADICAL if spin else WATER, spin=spin, basis='sto-3g', verbose=0)


def _trial(mf, direction):
    """Independent finite-field RHF/UHF including the applied nuclear energy."""
    other = multipole.with_field(scf.HF(mf.mol), direction[3:], efield=direction[:3])
    if getattr(mf, 'with_solvent', None):
        other = moist.attach(other, **mf.with_solvent.settings())
    if getattr(mf, 'with_pressure', None):
        other = mf._moved(other)
    other.conv_tol, other.conv_tol_grad = 1.e-12, 1.e-10
    other.direct_scf, other.max_cycle = False, 300
    other.kernel(dm0=None if mf.mol.spin else mf.make_rdm1())
    assert other.converged
    d = other.make_rdm1()
    if d.ndim == 3:
        d = d.sum(axis=0)
    surf = iso._surface(other)
    assert iso._change(iso._surface(mf), surf) is None
    xyz = mf.mol.atom_coords()
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    rr = mf.mol.intor_symmetric('int1e_rr', comp=9)
    moments = np.r_[mf.mol.atom_charges()@xyz,
                    (xyz.T@(mf.mol.atom_charges()[:, None]*xyz)).ravel()[[0, 4, 8, 1, 2, 5]]]
    moments[:3] -= np.einsum('aij,ij->a', r, d)
    moments[3:] -= np.einsum('aij,ij->a', rr[[0, 4, 8, 1, 2, 5]], d)
    return np.r_[other.energy_tot(), moments, d.ravel(), surf.volume(), surf['area'].sum()]


@pytest.mark.parametrize('spin,model', [(0, 'cpcm'), (1, 'pv'), (0, 'mix')])
def test_multipoles(spin, model):
    mol = molecule(spin)
    mf = _case(mol, model=model, tolerance=1.e-10)
    central = iso._surface(mf)
    result = electric.multipoles(mf)
    assert central is iso._surface(mf)
    assert result['field_residual'] < 1.e-8 and result['reciprocity_error'] < 2.e-8
    assert result['stencil_evaluations'] == result['displaced_scfs'] == 0
    response = np.block([[result['dipole_dipole'], result['dipole_quadrupole']],
                         [result['quadrupole_dipole'], result['quadrupole_quadrupole']]])
    u = np.random.default_rng(617).normal(size=9)
    u /= np.linalg.norm(u)
    h = .001
    p, m, pp, mm = (_trial(mf, k*h*u) for k in (1, -1, 2, -2))
    fd = (8*(p-m)-pp+mm)/(12*h)
    mu = np.r_[result['dipole'], result['quadrupole']]
    ds = result['surface_response']
    assert abs(ds['coords']).max() > 1.e-4
    pred = np.r_[-mu@u, response@u, u@result['density_response'].reshape(9, -1),
                 u@ds['volume'], u@ds['total_area']]
    np.testing.assert_allclose(fd, pred, atol=5.e-6, rtol=0.)


@pytest.mark.parametrize('spin,opts', [(0, dict(model='cpcm', point=True)),
                                       (1, dict(model='pv')), (0, dict(model='gost')),
                                       (0, dict(model='mix', xc='pbe0')),
                                       (1, dict(model='dpcm', xc='pbe', fit=True)),
                                       (0, dict(model='slic', scheme='MOIST2')),
                                       (0, dict(model='nle', nle_source='mixed'))])
def test_raman_displaced_scf(spin, opts):
    mol = molecule(spin)
    u = np.random.default_rng(14).normal(size=(mol.natm, 3))
    u /= np.linalg.norm(u)

    def build(t):
        other = mol.set_geom_(mol.atom_coords()+t*u, unit='Bohr', inplace=False)
        return _case(other, tolerance=1.e-10, **opts)

    mf = build(0.)
    result = electric.raman_response(mf)
    assert result['stencil_evaluations'] == 24 and result['displaced_scfs'] == 0
    assert result['field_residual'] < 1.e-8 and result['second_residual'] < 1.e-8
    assert result['translation'] < 2.e-7 and result['beta_difference'] < 1.e-7
    assert result['permutation_error'] < 2.e-6
    h = .0003
    p, m = (electric.polarizability(build(k)) for k in (h, -h))
    target = np.einsum('ax,axij->ij', u, result['derivative'])
    np.testing.assert_allclose((p-m)/(2*h), target, atol=8.e-6, rtol=0.)


def test_beta_and_origin():
    mf = _case(molecule(0), model='iefpcm', point=True, tolerance=1.e-10)
    report = electric.analyze(mf, cubic=True)
    shifted = electric.analyze(mf, cubic=True, origin=[.3, -1.4, .16], step=.0006)
    for key in ('dipole', 'polarizability', 'hyperpolarizability'):
        np.testing.assert_allclose(report[key], shifted[key], atol=2.e-6, rtol=0.)
    u = np.array([.3, -.8, .5])
    h = .002
    p, m, pp, mm = (_trial(mf, np.r_[k*h*u, np.zeros(6)]) for k in (1, -1, 2, -2))
    central = report['dipole']
    fd = (16*(p[1:4]+m[1:4])-pp[1:4]-mm[1:4]-30*central)/(12*h*h)
    target = np.einsum('ijk,j,k->i', report['hyperpolarizability'], u, u)
    np.testing.assert_allclose(fd, target, atol=4.e-5, rtol=0.)


def test_guards_and_matching():
    bare = scf.RHF(molecule(0))
    with pytest.raises(NotImplementedError, match='isodensity'):
        electric.analyze(bare)
    with pytest.raises(ValueError, match='tolerance'):
        electric.analyze(bare, tol=0.)
    draft = moist.attach(bare, 'C-PCM', 78.355, cavity='ISODENSITY', lebedev_order=11)
    with pytest.raises(ValueError, match='converge the continuum SCF'):
        electric.analyze(draft)
    mf = _case(molecule(0))
    center = iso._surface(mf)
    region = np.zeros((len(center['area']), 2), dtype=int)
    assert iso._change(center, center, region=(region, region+1)) == 'GOSTSHYP pressure switch'
    changed = copy(center)
    changed._state = dict(center._state, kept=center._state['kept'].copy())
    changed._state['kept'][0] ^= True
    assert iso._change(center, changed) == 'active surface points'
    with pytest.raises(ValueError, match='density step'):
        electric.raman_response(mf, step=0.)
    mf.with_solvent.equilibrium_solvation = False
    with pytest.raises(NotImplementedError, match='equilibrium'):
        electric.polarizability(mf)


def test_raman_projection():
    mf = _case(molecule(0), model='cpcm', tolerance=1.e-10)
    modes = electric.raman(mf, laser_nm=532., order=2, step=.00015)
    assert modes['stencil_evaluations'] == 12 and modes['displaced_scfs'] == 0
    assert modes['activity'].shape == modes['frequency'].shape == (3,)
    assert (modes['activity'] > 0.).all() and (modes['stokes'] > 0.).all()
    assert ((0. <= modes['depolarization']) & (modes['depolarization'] <= .75)).all()
    assert np.array_equal(modes['anchor'], iso._surface(mf)['anchor'])
    beta = electric.hyperpolarizability(mf)
    np.testing.assert_allclose(modes['hyperpolarizability'], beta, atol=2.e-5, rtol=0.)
