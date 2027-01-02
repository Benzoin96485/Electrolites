"""Independent geometry and electric-field tests of CVS-EE-ADC(2) vibrations.

python -m benchmarks.adc_cvs_vibration --tiny [--gpu]
python -m benchmarks.adc_cvs_vibration --adcc [--gpu]
python -m benchmarks.adc_cvs_vibration --stationary [--gpu]
python -m benchmarks.adc_cvs_vibration --bend [--gpu]
python -m benchmarks.adc_cvs_vibration --crossing [--gpu]
python -m benchmarks.adc_cvs_vibration --published
python -m benchmarks.adc_cvs_vibration --band [--gpu]
"""
import argparse
import json
import warnings

import numpy as np
from numpy.testing import assert_allclose
from pyscf import scf

from electrolites import adc_cvs_vibration as cv
from . import adc_df, radc_cvs, radc_grad, radc_triplet, uadc_grad, uadc_xas
from .radc_grad import ORIGIN
from .triplet_grad import _polish


def options(name):
    """Real 1s edges plus controls of the orbital partition."""
    if name in ('water', 'triplet', 'radical'):
        return dict(ncvs=1, triplet=name == 'triplet')
    if name in ('nitrogen', 'carbon'):
        core = int(name == 'carbon')
        return dict(core_orbitals=(core,), frozen=(1-core,))
    if name == 'selected':
        return dict(core_orbitals=(2,), frozen=(0, 3))
    if name == 'unequal':
        return dict(core_orbitals=((0,), (0, 1)), frozen=((6,), (5,)))
    if name == 'offset':
        return dict(core_orbitals=((1, 3), (1,)), frozen=((0, 6), (0, 5, 6)))
    raise ValueError(name)


def scanner(mol, name, *, fit=False, jk=False, corr=False, both=False, gpu=False,
            reference='solver', index=0, nstates=1, nroots=3, solver='auto'):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if jk:
        mf = mf.density_fit(auxbasis=adc_df.JK)
    return cv.Scanner(mf, index, nstates=nstates, nroots=nroots, backend='gpu' if gpu else 'cpu',
                      auxbasis=adc_df.RI if fit else None, solver=solver, origin=ORIGIN,
                      reference=reference, correlate_core=corr, include_double_core=both,
                      **options(name))


def _adcc(mf, nroots, eri=None, triplet=False):
    opts = dict(core=1, nroots=nroots, eri=eri, triplet=triplet)
    try:
        return radc_cvs.external_states(mf, residual_min_norm=1.e-10, **opts)
    except radc_cvs.AdccConvergenceError:
        # Keep the 1e-9 convergence criterion and require all requested
        # roots. Include smaller corrections in the search space.
        warnings.warn('retrying adcc with residual_min_norm=1e-13', RuntimeWarning)
        return radc_cvs.external_states(mf, residual_min_norm=1.e-13, **opts)


def _reference(mol, indices, *, name, fit, jk, corr, both, reference, adcc=False, field=None):
    """Fresh SCF, independent integrals and either determinant or adcc energies."""
    mf, shift = (uadc_grad if mol.spin else radc_grad).reference(mol, jk=jk, field=field, origin=ORIGIN)
    _polish(mf)
    eri = adc_df.ao_fit(mol) if fit else None
    selected = options(name)
    triplet = selected.get('triplet', False)
    if adcc:
        assert name in ('water', 'radical', 'triplet') and not (corr or both)
        st = _adcc(mf, 4, eri, triplet)
        omega = st.excitation_energy
        # adcc's full MP2 energy includes core-valence and core-core pairs.
        # Only the oo term enters our matched solver reference.
        mp = st.ground_state
        mp2 = (mp.energy_correction(2) if reference == 'all-active'
               else -.25*mp.reference_state.oovv.dot(mp.t2oo))
        moments = np.asarray(st.transition_dipole_moment)
    else:
        uhf = mf if mol.spin else mf.to_uhf()
        if mol.spin:
            spin = None
            frozen = selected.get('frozen', ((), ()))
            core = selected.get('core_orbitals', ((0,), (0,)))
        else:
            spin = radc_triplet._spin_one if triplet else radc_cvs._highest_weight
            frozen = (selected.get('frozen', ()),)*2
            core = (selected.get('core_orbitals', (0,)),)*2
        opts = dict(frozen=frozen, ao_eri=eri, spin_basis=spin, include_double_core=both)
        result = uadc_xas.determinants(uhf, core, nroots=max(indices)+2,
                                       correlate_core=corr, **opts)
        omega, mp2 = result.energy, result.mp2
        if reference == 'all-active' and not corr:
            mp2 = uadc_xas.determinants(uhf, core, nroots=1, correlate_core=True, **opts).mp2
        moments = -result.mu
    active = list(indices)
    w = omega[active]
    rest = np.delete(omega, active)
    if np.min(abs(rest[:, None]-w)) < 1.e-5:
        raise ValueError('insufficient external gap for the control')
    e0 = mf.e_tot+shift+mp2
    mu = moments[active]
    tensor = (2./3.)*mu.T @ (w[:, None]*mu)
    return np.array([e0+w.mean(), e0]), mu[0] if len(indices) == 1 else mu, tensor


def _max(x):
    return float(abs(x).max())


def independent(point, data, direction, field, *, step=.006, **settings):
    """Compare with fourth-order differences of reoptimized total energies.

    A first derivative of moments uses one phase for all three Cartesian
    components of an isolated bright line. Summed tensor derivatives need
    no phase choice, even for multiplets or a vanishing central dipole.
    """
    mol, indices = point.mol, point.indices
    e, mu0, tensor = _reference(mol, indices, **settings)
    assert_allclose(e, [point.energy, point.response.reference_energy], atol=1.e-8, rtol=0.)
    assert_allclose(tensor, point.strength_tensor, atol=1.e-8, rtol=0.)
    second = np.zeros((3, 2))
    first = np.zeros(2)
    dmu = np.zeros_like(mu0)
    dt = np.zeros((3, 3))
    bright = len(indices) == 1 and np.linalg.norm(mu0) > 1.e-5
    for i, sign in enumerate((0, -1, 1)):
        for k in (-2, -1, 1, 2):
            moved = mol.set_geom_(mol.atom_coords()+k*step*direction, unit='Bohr', inplace=False)
            energy, mu, value = _reference(moved, indices, field=sign*k*step*field, **settings)
            second[i] += (16 if abs(k) == 1 else -1)*(energy-e)/(12*step**2)
            if not sign:
                coefficient = {1: 8, -1: -8, 2: -1, -2: 1}[k]/(12*step)
                first += coefficient*energy
                dt += coefficient*value
                if bright:
                    dmu += coefficient*mu*np.sign(mu @ point.transition_dipole)
    slope = np.array([np.sum(g*direction) for g in (point.gradient, point.response.reference_gradient)])
    curvature = np.array([np.sum(data[k]*direction) for k in
                          ('gradient_derivative', 'reference_gradient_derivative')])
    static = np.array([data[k] @ field for k in
                       ('dipole_derivative', 'reference_dipole_derivative')])
    errors = dict(slope=_max(slope-first), curvature=_max(curvature-second[0]),
                  apt=_max(static-(second[1]-second[2])/4.)/float(np.linalg.norm(field)),
                  strength=_max(dt-data['strength_derivative']))
    if bright:
        errors['transition'] = _max(dmu-data['transition_derivative'])
    return errors


def check(name, fit, jk, *, gpu=False, corr=False, both=False, reference='solver', adcc=False):
    basis = 'cc-pvdz' if adcc else 'sto-3g'
    radical = name in ('radical', 'offset', 'unequal')
    mol = uadc_grad.radical(basis=basis) if radical else radc_grad.water(basis)
    options = dict(name=name, fit=fit, jk=jk, corr=corr, both=both, reference=reference)
    u = np.random.default_rng(91).normal(size=(mol.natm, 3))
    u /= np.linalg.norm(u)
    field = np.array([.034, -.015, .04])
    scan = scanner(mol, gpu=gpu, **options)
    data = scan.directional(u, step=.003, order=4)
    errors = independent(scan.result, data, u, field, adcc=adcc, **options)
    assert errors['slope'] < 1.e-7 and errors['curvature'] < 2.e-7, errors
    assert errors['apt'] < 2.e-6 and errors['strength'] < 1.e-6, errors
    assert errors.get('transition', 0.) < 1.e-6, errors
    overlap = min(s.overlap for s in data['samples'])
    return dict(**options, basis=basis, gpu=gpu, adcc=adcc, overlap=overlap, **errors)


def tiny():
    for name in ('water', 'radical', 'triplet'):
        for fit in (False, True):
            yield dict(name=name, fit=fit, jk=fit)
    for name in ('selected', 'unequal', 'offset'):
        for corr, both in ((False, False), (False, True), (True, False), (True, True)):
            yield dict(name=name, fit=corr, jk=not corr, corr=corr, both=both)
    for name in ('water', 'radical'):
        yield dict(name=name, fit=True, jk=False, reference='all-active')


def linear():
    from pyscf import gto

    return gto.M(atom='N 0 0 0; C 0 0 1.15; H 0 0 2.22', basis='sto-3g', verbose=0)


def bend(name, *, gpu=False, solver='auto'):
    """A linear HCN Pi pair splits when bent, at either K edge."""
    mol = linear()
    settings = dict(name=name, fit=False, jk=False, corr=False, both=False, reference='solver')
    scan = scanner(mol, nstates=2, nroots=4, gpu=gpu, solver=solver, **settings)
    direction = np.zeros((3, 3))
    direction[2] = [1., 0., .2]
    data = scan.directional(direction, step=.008, order=4)
    center = scan.result
    assert np.ptp(center.energies[:2]) < 1.e-11
    field = np.array([.016, .02, -.04])
    errors = independent(center, data, direction, field, step=.009, **settings)
    assert errors['slope'] < 1.e-7 and errors['curvature'] < 2.e-7, errors
    assert errors['apt'] < 2.e-6 and errors['strength'] < 1.e-6, errors
    coords = mol.atom_coords()
    coords[2, 0] += .05
    moved = mol.set_geom_(coords, unit='Bohr', inplace=False)
    scan(moved)
    split = scan.result
    assert np.ptp(split.energies[:2]) > 1.e-5 and split.overlap > .99
    # Independent state-by-state solves on the split surface. Each one
    # can be differentiated alone away from the seam.
    states = []
    for k in range(2):
        trial = scanner(moved, index=k, gpu=gpu, **settings)
        trial(moved)
        states.append(trial.result)
    for attribute in ('gradient', 'dm1', 'dipole', 'energy'):
        mean = np.mean([getattr(p.response, attribute) for p in states], axis=0)
        assert_allclose(mean, getattr(split.response, attribute), atol=1.e-8, rtol=0.)
    assert_allclose(states[0].strength_tensor+states[1].strength_tensor,
                    split.strength_tensor, atol=1.e-8, rtol=0.)
    return dict(edge=name, gpu=gpu, solver=solver, omega=center.response.omega,
                oscillator=center.oscillator_strength, split=float(np.ptp(split.energies[:2])),
                overlap=split.overlap, **errors)


def crossing(*, gpu=False, solver='auto'):
    """The lowest observable Pi pair in LiH+ changes spectral rank."""
    from pyscf import gto

    def geom(distance):
        return gto.M(atom=f'Li 0 0 0; H 0 0 {distance}', charge=1, spin=1,
                     basis='sto-3g', verbose=0)

    settings = dict(name='radical', fit=False, jk=False, corr=False, both=False, reference='solver')
    for count, start, finish in [(2, (2, 3), (3, 4)), (1, (4,), (2,))]:
        scan = scanner(geom(1.17), index=start[0], nstates=count, nroots=6, gpu=gpu,
                       solver=solver, **settings)
        for d, expected in [(1.17, start), (1.18, finish)]:
            scan(geom(d))
            p = scan.result
            assert p.indices == expected and p.overlap > .999
            e, _, tensor = _reference(p.mol, expected, **settings)
            assert_allclose(e[0], p.energy, atol=1.e-9, rtol=0.)
            assert_allclose(tensor, p.strength_tensor, atol=1.e-9, rtol=0.)
            axial = float(tensor[2, 2])
            transverse = float(tensor.trace()-axial)
            if count == 2:
                assert axial < 1.e-12 and transverse > 1.e-6
            else:
                assert transverse < 1.e-12 and axial > 1.e-6
            yield dict(distance=d, group=expected, overlap=p.overlap, gpu=gpu,
                       solver=solver, omega=p.response.omega, axial=axial, transverse=transverse)


def _covariance(result):
    """Translation and rotation identities for gradients and tensor moments."""
    p = result.point
    eye = np.eye(3)
    motions = np.cross(eye[:, None], p.mol.atom_coords()-p.response.origin)
    residual = []
    for h, g, apt, mu in [(result.hessian, p.gradient, result.apt, p.response.dipole),
                          (result.reference_hessian, p.response.reference_gradient,
                           result.reference_apt, p.response.reference_dipole)]:
        residual.extend([_max(h.sum(axis=0)),
                         _max(np.einsum('dax,abxy->dby', motions, h)-np.cross(eye[:, None], g)),
                         _max(apt.sum(axis=0)-p.mol.charge*eye),
                         _max(np.einsum('dax,axy->dy', motions, apt)-np.cross(eye, mu))])
    # A degenerate pair has an arbitrary in-plane basis. Its summed
    # tensor still transforms as R F R^T in the laboratory frame.
    tensor, derivative = p.strength_tensor, result.strength_derivative
    generator = np.cross(eye[:, None], eye).transpose(0, 2, 1)
    expected = generator @ tensor - tensor @ generator
    residual.extend([_max(derivative.sum(axis=0)),
                     _max(np.einsum('dax,axij->dij', motions, derivative)-expected)])
    return max(residual)


def _isotopes(result):
    """Check a stationary stretch with H and D using a reduced mass."""
    from pyscf.data import nist

    p = result.point
    mol = p.mol
    k = result.hessian[1, 1, 2, 2]
    assert k > 0
    rows = []
    for isotope in (1.007825032, 2.014101778):
        m = np.array([mol.atom_mass_list(isotope_avg=True)[0], isotope])
        ir = result.ir(mass=m)
        reduced = m.prod()/m.sum()
        omega = np.sqrt(k/(reduced*nist.AMU2AU))
        slope = result.apt[1, 2, 2]-mol.charge*m[1]/m.sum()
        intensity = slope**2/reduced * (
            np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU))
        assert_allclose(ir['frequency'], [omega*nist.HARTREE2WAVENUMBER], atol=.005, rtol=0.)
        assert_allclose(ir['ir_intensity'], [intensity], atol=.002, rtol=0.)
        scale = np.sqrt(omega*reduced*nist.AMU2AU)
        for key in ('strength_derivative', 'transition_derivative'):
            assert_allclose(abs(ir[key][0]), abs(getattr(result, key)[1, 2])/scale,
                            atol=2.e-6, rtol=0.)
        rows.append([float(ir[key][0]) for key in ('frequency', 'ir_intensity')])
    return rows


def stationary(atom, index, nstates, *, gpu=False, triplet=False, fit=False, distance=None):
    """Optimize a diatomic centroid or use a supplied stationary geometry."""
    from scipy.optimize import brentq
    from .adc_vibration import diatomic

    name = 'radical' if atom == 'B' else ('triplet' if triplet else 'water')
    settings = dict(name=name, fit=fit, jk=fit, corr=False, both=False, reference='solver')
    bracket = (1.18, 1.35) if atom == 'B' else (1.42, 1.61)
    scan = scanner(diatomic(atom, sum(bracket)/2), index=index, nstates=nstates, nroots=4,
                   gpu=gpu, **settings)

    def slope(d):
        return scan(diatomic(atom, d))[1][1, 2]

    if distance is None:
        distance = brentq(slope, *bracket, xtol=1.e-9)
    assert abs(slope(distance)) < 1.e-7
    result = scan.hessian(order=4, step=.003)
    cov = _covariance(result)
    assert cov < 2.e-6, cov
    motion = np.zeros((2, 3))
    motion[1, 2] = 1.
    data = dict(gradient_derivative=result.hessian[1, :, 2],
                reference_gradient_derivative=result.reference_hessian[1, :, 2],
                dipole_derivative=result.apt[1, 2],
                reference_dipole_derivative=result.reference_apt[1, 2],
                transition_derivative=result.transition_derivative[1, 2],
                strength_derivative=result.strength_derivative[1, 2])
    errors = independent(scan.result, data, motion, np.array([0., 0., .04]), **settings)
    assert errors['curvature'] < 2.e-7 and errors['apt'] < 2.e-6, errors
    assert errors['strength'] < 1.e-6 and errors.get('transition', 0.) < 1.e-6, errors
    return dict(atom=atom, index=index, nstates=nstates, triplet=triplet, fit=fit, gpu=gpu,
                distance=distance, energy=result.point.energy, omega=result.point.response.omega,
                oscillator=result.point.oscillator_strength, isotopes=_isotopes(result),
                covariance=cov, **errors)


def stationary_cases():
    for index, count in ((0, 1), (1, 2)):
        yield dict(atom='Li', index=index, nstates=count)
    yield dict(atom='Li', index=0, nstates=1, triplet=True)
    yield dict(atom='B', index=0, nstates=2, fit=True)
    yield dict(atom='B', index=2, nstates=1, fit=True)


def _oscillator_levels(r, center, scale, count):
    """Oscillator eigenfunctions in the physical bond coordinate in bohr."""
    from scipy.special import eval_hermite, gammaln

    n = np.arange(count)[:, None]
    q = scale*(r-center)
    coefficients = np.sqrt(scale/np.sqrt(np.pi))*np.exp(-.5*(n*np.log(2)+gammaln(n+1)))
    return coefficients*eval_hermite(n, q)*np.exp(-.5*q*q)


def band(ground, excited, *, isotope, temperature, ht, backend='cpu'):
    """Independent LiH sum over vibrational levels in the bond coordinate."""
    from pyscf.data import nist
    from scipy.special import voigt_profile

    p, q = ground.point, excited.point
    mass = np.array([p.mol.atom_mass_list(isotope_avg=True)[0], isotope])
    reduced = nist.AMU2AU*mass.prod()/mass.sum()
    k0, k1 = ground.reference_hessian[1, 1, 2, 2], excited.hessian[1, 1, 2, 2]
    w = np.sqrt(np.array([k0, k1])/reduced)
    scale = np.sqrt(reduced*w)
    bond = [x.mol.atom_coords()[1, 2]-x.mol.atom_coords()[0, 2] for x in (p, q)]
    r, weights = np.polynomial.legendre.leggauss(190)
    width = 13./min(scale)
    r = np.mean(bond)+r*width
    n = 24
    initial = _oscillator_levels(r, bond[0], scale[0], n)
    final = _oscillator_levels(r, bond[1], scale[1], n)
    mu = np.broadcast_to(p.transition_dipole, (len(r), 3)).copy()
    if ht:
        mu += (r-bond[0])[:, None]*ground.transition_derivative[1, 2]
    lines = np.einsum('nr,r,rm,kr->nkm', initial, weights*width, mu, final, optimize=True)
    level = np.arange(n)
    population = np.exp(-level*w[0]*nist.HARTREE2J/(nist.BOLTZMANN*temperature)) if (
        temperature > 0) else (level == 0)
    intensities = np.sum(lines**2, axis=2)*(population/population.sum())[:, None]
    gap = q.energy-p.response.reference_energy
    energy = nist.HARTREE2WAVENUMBER*(gap + np.subtract.outer((level+.5)*w[1], (level+.5)*w[0]).T)
    grid = np.linspace(435000., 475000., 201)
    spectrum = ground.vibronic(excited, grid=grid, ht=ht, mass=mass, temperature=temperature,
                               gamma=240., sigma=100., backend=backend)
    profiles = voigt_profile(grid[:, None]-energy.ravel(), 100., 240.)
    reference = (2./3.)*grid/nist.HARTREE2WAVENUMBER*(profiles @ intensities.ravel())
    error = _max(reference-spectrum['oscillator_density'])/_max(reference)
    assert abs(spectrum['e00']-energy[0, 0]) < 1.e-6 and error < 2.e-9, error
    return dict(backend=backend, isotope=isotope, temperature=temperature, ht=ht,
                e00=float(energy[0, 0]), relative=error, peak=float(reference.max()))


def bands(*, gpu=False):
    """Use CPU electronic Hessians with optional device thermal propagation."""
    from .adc_vibration import _bond, diatomic

    scan = scanner(diatomic('Li', 1.52), 'water', nroots=4)
    _bond(scan, 'Li', True)
    ground = scan.hessian(order=4)
    scan(diatomic('Li', 1.5052902321))
    excited = scan.hessian(order=4)
    for isotope in (1.007825032, 2.014101778):
        for temperature in (0., 600.):
            for ht in (False, True):
                yield band(ground, excited, isotope=isotope, temperature=temperature, ht=ht,
                           backend='gpu' if gpu else 'cpu')


def published(basis):
    """Optional derivative check using the authors' cvs-adc-grad package."""
    import adc_gradient

    mol = radc_grad.water(basis)
    direction = np.zeros((3, 3))
    direction[1, 1] = 1.
    scan = scanner(mol, 'water', reference='all-active')
    data = scan.directional(direction, step=.001, order=4)
    column = data['gradient_derivative']
    # The y motion of O changes both O-H distances. Fourth-order
    # polarization at 0.006 bohr loses several ppm in this column.
    h = .0025
    second_weights = {1: 1.5, 2: -.15, 3: 1./90.}
    first_weights = {1: .75, 2: -.15, 3: 1./60.}
    steps = (-3, -2, -1, 1, 2, 3)
    external = np.zeros_like(column)
    curvature = 0.
    for k in (0, *steps):
        moved = mol.set_geom_(mol.atom_coords()+h*k*direction, unit='Bohr', inplace=False)
        mf = radc_grad.reference(moved)[0]
        _polish(mf)
        st = _adcc(mf, 3)
        grad = adc_gradient.gradient(st.reference_state, st.excitation_vector[0],
                                     'cvs-adc2', backend='pyscf', molecule=moved, scf=mf)
        grad.compute_ao()
        value = grad.get_gradient()
        energy = mf.e_tot+st.excitation_energy[0]+st.ground_state.energy_correction(2)
        if k == 0:
            baseline = energy
            assert_allclose(baseline, scan.result.energy, atol=1.e-8, rtol=0.)
            gradient_error = _max(value-scan.result.gradient)
        else:
            external += np.sign(k)*first_weights[abs(k)]*value/h
            curvature += second_weights[abs(k)]*(energy-baseline)/(h*h)
    # Recover every mixed partial independently by polarization of the
    # second directional derivative of the total adcc energy.
    def second(u):
        total = 0.
        for k in steps:
            moved = mol.set_geom_(mol.atom_coords()+h*k*u, unit='Bohr', inplace=False)
            mf = radc_grad.reference(moved)[0]
            _polish(mf)
            st = _adcc(mf, 3)
            energy = mf.e_tot+st.excitation_energy[0]+st.ground_state.energy_correction(2)
            total += second_weights[abs(k)]*(energy-baseline)/(h*h)
        return total

    numerical = np.empty_like(column)
    for i, unit in enumerate(np.eye(column.size).reshape(-1, *column.shape)):
        if np.array_equal(unit, direction):
            numerical.flat[i] = curvature
        else:
            numerical.flat[i] = (second((direction+unit)/np.sqrt(2.))
                                 - second((direction-unit)/np.sqrt(2.)))/2.
    assert_allclose(column, numerical, atol=2.e-7, rtol=0.)
    return dict(basis=basis, gradient_error=gradient_error, hessian_column_error=_max(column-external),
                adcc_column_error=_max(column-numerical), external_vs_adcc=_max(external-numerical),
                curvature=float(column[1, 1]), adcc=float(curvature), published=float(external[1, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--tiny', action='store_true')
    modes.add_argument('--adcc', action='store_true')
    modes.add_argument('--stationary', action='store_true')
    modes.add_argument('--bend', action='store_true')
    modes.add_argument('--crossing', action='store_true')
    modes.add_argument('--published', action='store_true')
    modes.add_argument('--band', action='store_true')
    args = parser.parse_args()
    if args.band:
        for row in bands(gpu=args.gpu):
            print(json.dumps(row), flush=True)
    elif args.published:
        if args.gpu:
            parser.error('--published uses the host derivative routines')
        for basis in ('sto-3g', 'cc-pvdz'):
            print(json.dumps(published(basis)), flush=True)
    elif args.crossing:
        for row in crossing(gpu=args.gpu):
            print(json.dumps(row), flush=True)
    elif args.bend:
        for name in ('nitrogen', 'carbon'):
            print(json.dumps(bend(name, gpu=args.gpu)), flush=True)
    elif args.stationary:
        for opts in stationary_cases():
            print(json.dumps(stationary(**opts, gpu=args.gpu)), flush=True)
    elif args.tiny:
        for opts in tiny():
            print(json.dumps(check(**opts, gpu=args.gpu)), flush=True)
    else:
        for name in ('water', 'radical'):
            for fit in (False, True):
                for reference in ('solver', 'all-active'):
                    print(json.dumps(check(name, fit, fit, gpu=args.gpu, reference=reference,
                                           adcc=True)), flush=True)


if __name__ == '__main__':
    main()
