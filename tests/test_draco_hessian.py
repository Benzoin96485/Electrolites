"""Public DRACO derivative checks with invented coefficients and no external files."""
import numpy as np
from pyscf import gto, scf
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.draco_hessian import EXAMPLE, RADICAL, WATER, _case, _values, check, stretch
from electrolites import _draco_integrals, _draco_radii, _eeq, draco, draco_hessian, moist


def _move(mol, d):
    return mol.set_geom_(mol.atom_coords()+d, unit='Bohr', inplace=False)


def _fd(function, displacement):
    p, m, pp, mm = (function(d*displacement) for d in (1., -1., 2., -2.))
    return (8.*(p-m)-pp+mm)/(12.*displacement)


def _mol(radical=False):
    return gto.M(atom=RADICAL if radical else WATER, basis='sto-3g',
                 spin=int(radical), verbose=0)


def test_charge_and_radius_hessians():
    # The two different coordination functions, a static element and a
    # nonzero molecular charge enter the same constrained EEQ solve.
    mol = gto.M(atom='C .1 0 0; O 1.13 .55 .05; O -1.05 .72 0; H -.02 -1.12 .1',
                charge=-1, verbose=0)
    provider = draco.Draco(EXAMPLE, acidity=.10)
    result = _draco_radii.derivatives(mol, provider)
    n = mol.natm
    assert abs(result['charges'].sum()+1.) < 1.e-13
    assert abs(result['charge1'].sum(axis=0)).max() < 1.e-12
    assert abs(result['charge2'].sum(axis=0)).max() < 1.e-12
    assert abs(result['radius2'][0]).max() == 0.
    assert abs(result['radius2'][1]).max() > .01
    assert np.array_equal(result['radius2'], _draco_radii.derivatives(
        mol, draco.Draco(EXAMPLE, acidity=.5))['radius2'])

    def pullbacks(m):
        _, pull = _eeq.charges(m.atom_charges(), m.atom_coords(), m.charge)
        return np.stack([[f(row).ravel() for row in np.eye(n)] for f in (pull, provider(m)[1])])

    jac = np.stack((result['charge1'], result['radius1']))
    h = np.stack((result['charge2'], result['radius2']))
    assert abs(jac-pullbacks(mol)).max() < 1.e-13
    assert abs(h-h.swapaxes(-1, -2)).max() < 1.e-13
    for axis in np.eye(3*n):
        fd = _fd(lambda t: pullbacks(_move(mol, t*axis.reshape(n, 3))), .0005)
        assert abs(fd-h @ axis).max() < 1.e-9
    r = Rotation.from_rotvec([.34, -.53, .12]).as_matrix()
    turned = mol.set_geom_(mol.atom_coords() @ r.T+3., unit='Bohr', inplace=False)
    rotated = _draco_radii.derivatives(turned, provider)
    block = np.kron(np.eye(n), r)
    for key in ('charge2', 'radius2'):
        assert abs(rotated[key]-block @ result[key] @ block.T).max() < 1.e-12


@pytest.mark.parametrize('gaussian', [False, True])
def test_fixed_density_hessian_and_fock(gaussian):
    mf = _case(_mol(), gaussian=gaussian, order=11)
    s, dm = mf.with_solvent, mf.make_rdm1()
    data = _draco_integrals.fixed(s, dm, 5.)
    assert abs(data['gradient']-s.grad(dm)).max() < 1.e-12
    assert abs(data['hessian']-data['fixed_radii']).max() > 1.e-4
    small = _draco_integrals.fixed(s, dm, .6)
    for key in ('gradient', 'hessian', 'fock1'):
        assert abs(small[key]-data[key]).max() < 2.e-12
    with pytest.raises(MemoryError):
        _draco_integrals.fixed(s, dm, .01)
    unit = np.random.default_rng(314).normal(size=(3, 3))
    unit /= np.linalg.norm(unit)

    def at(t):
        other = moist.Continuum(_move(mf.mol, t*unit), **s.settings())
        e, v = other.kernel(dm)
        return np.r_[other.grad(dm).ravel(), v.ravel()]

    fd = _fd(at, .0002)
    assert abs(data['hessian'] @ unit.ravel()-fd[:9]).max() < 5.e-10
    assert abs(unit.ravel() @ data['fock1'].reshape(9, -1)-fd[9:]).max() < 5.e-10


def test_public_energy_stencil_and_rotation():
    data = check(_mol(), dict(tolerance=1.e-10), stencil=True)
    assert data['full_hessian'] < 3.e-7
    assert data['full_dipole'] < 8.e-7
    assert data['changed_stencil_points'] == 0
    assert data['radius_curvature'] > 1.e-4
    assert data['response_residual'] < 1.e-9
    assert max(data[k] for k in ('translation', 'dipole_translation', 'asymmetry',
                                 'quarter_turn', 'dipole_turn')) < 2.e-8
    # The discrete angular quadrature has a real nonzero torque response.
    assert data['rotation'] > 1.e-5
    for key in ('angular', 'direction'):
        for row in data[key]:
            assert row['energy2'] < 5.e-7
            assert row['gradient1'] < 5.e-7
            assert row['dipole1'] < 1.e-6


@pytest.mark.parametrize('radical,options', [
    (True, {}),
    (False, dict(gaussian=True, model='cosmo', fit=True)),
    (False, dict(xc='pbe0')),
    (True, dict(xc='pbe', gaussian=True)),
    (False, dict(xc='tpss', fit=True)),
    (True, dict(xc='tpss', fit=True)),
])
def test_response_columns(radical, options):
    mol = _mol(radical)
    mf = _case(mol, **options)
    result = draco_hessian.analyze(mf, level_shift=.2)
    assert result['translation'] < 2.e-7
    assert result['dipole_translation'] < 2.e-7
    assert result['stencil_evaluations'] == 0
    h, apt = result['hessian'], result['dipole_derivative']
    unit = np.zeros((3, 3))
    unit[1, 1] = 1.
    step = .002
    p, m, pp, mm = (_values(_case(_move(mol, a*step*unit), **options))
                     for a in (1., -1., 2., -2.))
    fd = (8.*(p-m)-pp+mm)/(12.*step)
    second = (16.*(p[0]+m[0])-pp[0]-mm[0]-30.*float(mf.energy_tot()))/(12.*step**2)
    assert abs(h[1, 1, 1, 1]-second) < 2.e-6
    assert abs(h[1, :, 1].ravel()-fd[1:10]).max() < 2.e-6
    assert abs(apt[1, 1]-fd[-3:]).max() < 4.e-6


def test_stationary_stretch_and_solute_intensity():
    result = stretch({})
    assert result['max_gradient'] < 1.e-7
    assert result['ir'] > 0.
    assert result['frequency'] > 500.
    assert result['residual'] < .01


def test_static_radius_and_vacuum_limits():
    mol = _mol()
    bare = scf.RHF(mol).run(conv_tol=1.e-13)
    static = draco.Draco({'O': None, 'H': None})
    wet = moist.attach(scf.RHF(mol), radii=static, cavity='ISWIG', lebedev_order=11)
    wet.run(conv_tol=1.e-13)
    fixed = draco_hessian.analyze(wet)['electrostatic']
    assert np.array_equal(fixed['hessian'], fixed['fixed_radii'])
    assert abs(fixed['radius_curvature']).max() == 0.
    dry = moist.attach(scf.RHF(mol), eps=1., radii=draco.Draco(EXAMPLE, acidity=.1),
                       cavity='ISWIG', lebedev_order=11).run(conv_tol=1.e-13)
    assert abs(draco_hessian.kernel(dry)-bare.Hessian().kernel()).max() < 2.e-7


def test_shift_cutoff_both_sides_and_stale():
    mf = _case(_mol(), order=11)
    s = mf.with_solvent
    active = s._host['switch_fun']
    pivot = active[np.argmin(abs(active-.4))]
    for sign in (1., -1.):
        test = moist.attach(scf.RHF(mf.mol), **dict(s.settings(),
                            switch_cutoff=pivot*(1.+sign*1.e-10)))
        test.run(conv_tol=1.e-12)
        with pytest.raises(ValueError, match='hard screening cutoff'):
            draco_hessian.kernel(test)
    parent = s._host
    with pytest.raises(ValueError, match='surface changed'):
        draco_hessian.analyze(mf, method='gradient')
    assert s._host is parent
    s.eps = 5.
    with pytest.raises(ValueError, match='stale'):
        draco_hessian.kernel(mf)


def test_guards():
    mf = _case(_mol())
    for bad in (dict(method='fd'), dict(step=0.), dict(step=np.nan),
                dict(order=6), dict(strict_surface='true'), dict(response_tol=0.),
                dict(max_cycle=True), dict(level_shift=-1.e-3)):
        with pytest.raises(ValueError):
            draco_hessian.kernel(mf, **bad)
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='equilibrium'):
        draco_hessian.kernel(mf)
    mf.with_solvent.frozen = False
    mf.mo_occ[0] = 1.5
    with pytest.raises(NotImplementedError, match='integer'):
        draco_hessian.kernel(mf)
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        draco_hessian.kernel(mf)
    with pytest.raises(NotImplementedError, match='DRACO radii'):
        draco_hessian.kernel(scf.RHF(_mol()))
    custom = draco.Draco(EXAMPLE, acidity=.1, charges=lambda *args: _eeq.charges(*args))
    with pytest.raises(NotImplementedError, match='native EEQ'):
        _draco_radii.derivatives(_mol(), custom)


def test_scf_driver_reuses_orbitals_not_old_results():
    mf = _case(_mol(), model='cosmo', gaussian=True)
    s = mf.with_solvent
    old = s._host, s._matrix, s._fields, s._stored
    s.equilibrium_solvation = False
    driver = mf.Hessian()
    h = driver.kernel(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    apt = driver.dipole_derivative
    assert isinstance(h, np.ndarray) and isinstance(apt, np.ndarray)
    assert driver.response_residual < 1.e-9
    idx = [2, 0]
    block = driver.hess(atmlst=idx)
    assert not np.shares_memory(h, block)
    assert abs(block-h[np.ix_(idx, idx)]).max() < 1.e-12
    assert abs(apt[idx]-driver.dipole_derivative).max() < 1.e-12
    assert not s.equilibrium_solvation
    assert all(a is b for a, b in zip(old, (s._host, s._matrix, s._fields, s._stored)))
    with pytest.raises(ValueError, match='distinct atom'):
        driver.kernel(atmlst=[1, 1])
    assert driver.de is None and driver.dipole_derivative is None
    with pytest.raises(ValueError, match='converged'):
        driver.kernel(mo_energy=mf.mo_energy+.001)
    mf.mo_energy = mf.mo_energy+.001
    with pytest.raises(ValueError, match='stale'):
        driver.kernel()


def test_unsupported_moist_scf_drivers():
    mol = _mol()
    active = draco.Draco(EXAMPLE, acidity=.1)
    for kw in ({}, dict(radii=active, cavity='DROP'),
               dict(radii=active, cavity='ISWIG', method='IEF-PCM'),
               dict(radii=active, cavity='ISWIG', nonelectrostatic=draco._CDS('water')),
               dict(radii=draco.Draco(EXAMPLE, acidity=.1, charges=lambda *a: _eeq.charges(*a)),
                    cavity='ISWIG')):
        with pytest.raises(NotImplementedError, match='EEQ DRACO'):
            moist.attach(scf.RHF(mol), **kw).Hessian()
    with pytest.raises(NotImplementedError):
        _case(mol, drop=True, order=11).Hessian()


def test_drop_reequilibrated_gradient_and_parent_isolation():
    mol = _mol()
    # For this geometry the 50-point surface changes labels at .001 bohr.
    with pytest.raises(ValueError, match='surface changed'):
        draco_hessian.kernel(_case(mol, drop=True, order=11), method='gradient')
    mf = _case(mol, drop=True, order=7)
    s = mf.with_solvent
    original = (s._host, s._matrix, s._fields, mf.mo_coeff, mf.chkfile)
    with pytest.raises(NotImplementedError, match='iSwiG'):
        draco_hessian.kernel(mf)
    result = draco_hessian.analyze(mf, method='gradient', step=.001)
    assert all(a is b for a, b in zip(original, (
        s._host, s._matrix, s._fields, mf.mo_coeff, mf.chkfile)))
    assert result['minimum_overlap'] > .999
    assert not result['surface_changes']
    assert result['stencil_evaluations'] == 18
    direction = np.random.default_rng(314).normal(size=mol.atom_coords().shape)
    direction /= np.linalg.norm(direction)
    step = .003
    energies = [float(_case(_move(mol, i*step*direction), drop=True, order=7).energy_tot())
                for i in (1., -1., 2., -2.)]
    fd = (16.*sum(energies[:2])-sum(energies[2:])-30.*float(mf.energy_tot()))/(12.*step**2)
    h = np.einsum('abxy,ax,by', result['hessian'], direction, direction)
    assert abs(fd-h) < 2.e-6


def test_noncanonical_stale_and_wrong_operator():
    mf = _case(_mol())
    mf.mo_energy[0] += .25
    with pytest.raises(ValueError, match='noncanonical'):
        draco_hessian.kernel(mf)
    mf.mo_energy[0] -= .25
    mf.get_hcore = lambda *args: np.eye(mf.mol.nao)
    with pytest.raises(NotImplementedError, match='unperturbed'):
        draco_hessian.kernel(mf)
