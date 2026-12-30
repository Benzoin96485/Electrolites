"""Independent controls for tracked valence EE-ADC(2) vibrations.

    python -m benchmarks.adc_vibration --cpu-only
    python -m benchmarks.adc_vibration --stationary
    python -m benchmarks.adc_vibration --radical
    python -m benchmarks.adc_vibration --adcc

Use single-threaded BLAS. The small controls construct determinant
Hamiltonians and first and second order ground coefficients directly.
The optional molecular controls use adcc 0.17.0 on a second SCF solve.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from scipy.optimize import brentq, root

from electrolites.adc_vibration import Scanner
from . import adc_df, radc_cvs, radc_grad, uadc_grad
from .triplet_grad import _polish

ORIGIN = np.array([.15, -.17, .23])


def diatomic(atom, distance):
    return gto.M(atom=f'{atom} 0 0 0; H 0 0 {distance}', basis='sto-3g', verbose=0,
                 spin=int(atom == 'B'), charge=int(atom == 'B'))


def scanner(mol, index, *, gpu=False, fit=False, jk=False, frozen=None):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if jk:
        mf = mf.density_fit(auxbasis=adc_df.JK)
    return Scanner(mf, index, nroots=index+3, backend='gpu' if gpu else 'cpu', frozen=frozen,
                   auxbasis=adc_df.RI if fit else None, origin=ORIGIN,
                   verify_count=not mol.spin)


def _reference(mol, index, *, fit, jk, frozen=None, field=None, adcc=False):
    """Fresh SCF and independent energy and transition moment at each point."""
    mf, shift = (uadc_grad if mol.spin else radc_grad).reference(
        mol, jk=jk, field=field, origin=ORIGIN)
    _polish(mf)
    eri = adc_df.ao_fit(mol) if fit else None
    if adcc:
        if frozen is not None:
            raise ValueError('use the all-active adcc control')
        st = radc_cvs.external_states(mf, core=0, nroots=4, eri=eri)
        omega = st.excitation_energy
        corr = st.ground_state.energy_correction(2)
        mu = st.transition_dipole_moment[index]
    else:
        if mol.spin:
            data = adc_df.independent(
                mf, eri, 'ee', nroots=index+2, frozen=frozen or ((), ()))
            transition = data.transition[:, index].sum(axis=0)
        else:
            data = radc_cvs.independent(
                mf, 'ee', core=tuple(np.flatnonzero(mf.mo_occ)), nroots=index+2, eri=eri,
                correlate_core=True, include_double_core=True, frozen=frozen or ())
            transition = data.x[index]
        omega, corr = data.energy, data.mp2
        mu = np.einsum('pq,xpq->x', transition, mol.intor('int1e_r', comp=3))
    if np.min(abs(np.delete(omega, index)-omega[index])) < 1.e-5:
        raise ValueError('finite-difference control requires an isolated root')
    e0 = mf.e_tot + shift + corr
    return np.array([e0+omega[index], e0]), np.asarray(mu)


def independent(point, direction, field, *, step=.005, **settings):
    """Fourth-order differences of total energies including nuclear field energy.

    Along (R,F)=(R0+t*u,±t*v), the difference of the two second
    derivatives is -4 u.APT.v. The same stencil at F=0 gives both
    force constants and a signed transition derivative. Here the
    center has a nonzero dipole, so a dipole phase control is valid.
    """
    mol, index = point.mol, point.index
    e, mu = _reference(mol, index, **settings)
    np.testing.assert_allclose(e, [point.energy, point.response.reference_energy],
                               atol=2.e-8, rtol=0.)
    if np.linalg.norm(mu) < 1.e-3:
        raise ValueError('use a bright center for the independent dipole phase control')
    np.testing.assert_allclose(mu*np.sign(mu @ point.transition_dipole),
                               point.transition_dipole, rtol=0., atol=2.e-7)
    second = np.zeros((3, 2))
    dmu = np.zeros(3)
    for i, sign in enumerate((0, -1, 1)):
        for k in (-2, -1, 1, 2):
            moved = mol.set_geom_(mol.atom_coords()+k*step*direction, unit='Bohr', inplace=False)
            energy, value = _reference(moved, index, field=sign*k*step*field, **settings)
            second[i] += (16 if abs(k) == 1 else -1)*(energy-e)/(12*step**2)
            if sign == 0:
                phase = np.sign(value @ point.transition_dipole)
                dmu += {1: 8, -1: -8, 2: -1, -2: 1}[k]*phase*value/(12*step)
    return second[0], (second[1]-second[2])/4., dmu


def errors(point, data, direction, field, **options):
    second, mixed, transition = independent(point, direction, field, **options)
    predicted = np.array([np.sum(data[k]*direction) for k in
                          ('gradient_derivative', 'reference_gradient_derivative')])
    static = np.array([data[k] @ field for k in
                       ('dipole_derivative', 'reference_dipole_derivative')])
    return dict(curvature=float(abs(predicted-second).max()),
                apt=float(abs(static-mixed).max()/np.linalg.norm(field)),
                transition=float(abs(data['transition_derivative']-transition).max()))


def _report(data):
    print(json.dumps(data, sort_keys=True), flush=True)
    for key, limit in [('curvature', 1.e-7), ('apt', 1.e-6), ('transition', 1.e-6)]:
        if not data[key] < limit:
            raise AssertionError(f'{key} error {data[key]:.6g} >= {limit:.6g}')


def checks(gpu=False, adcc=False):
    """A generic displacement and tilted field in distorted H2O and NH2."""
    rng = np.random.default_rng(3702)
    basis = 'cc-pvdz' if adcc else 'sto-3g'
    for name, mol in [('H2O', radc_grad.water(basis)), ('NH2', uadc_grad.radical(basis=basis))]:
        u = rng.normal(size=(mol.natm, 3))
        u /= np.linalg.norm(u)
        field = np.array([.034, -.015, .04])
        cases = [(False, False), (True, True)]
        if not adcc:
            cases += [(False, True), (True, False)]
        for fit, jk in cases:
            start = perf_counter()
            frozen = None if adcc else (((0,), ()) if mol.spin else (0,))
            options = dict(fit=fit, jk=jk, frozen=frozen)
            scan = scanner(mol, 0, gpu=gpu, **options)
            data = scan.directional(u, step=.004, order=4)
            out = errors(scan.result, data, u, field, adcc=adcc, **options)
            _report(dict(name=name, basis=basis, adcc=adcc, gpu=gpu, fit=fit, jk=jk, frozen=frozen,
                         elapsed=perf_counter()-start, **out))


def covariance(result):
    """Translational and infinitesimal rotational identities in the lab frame."""
    point = result.point
    mol = point.mol
    q = mol.charge
    xyz = mol.atom_coords()-point.response.origin
    axial = np.eye(3)
    rotations = np.cross(axial[:, None], xyz)
    static = point.response
    h_error = t_error = 0.
    for h, grad in [(result.hessian, point.gradient),
                    (result.reference_hessian, static.reference_gradient)]:
        rotated = np.einsum('dax,abxy->dby', rotations, h)
        h_error = max(h_error, abs(h.sum(axis=0)).max(),
                      abs(rotated-np.cross(axial[:, None], grad)).max())
    for apt, mu, charge in [(result.apt, static.dipole, q),
                            (result.reference_apt, static.reference_dipole, q),
                            (result.transition_derivative, point.transition_dipole, 0.)]:
        rotated = np.einsum('dax,axy->dy', rotations, apt)
        t_error = max(t_error, abs(apt.sum(axis=0)-charge*axial).max(),
                      abs(rotated-np.cross(axial, mu)).max())
    return float(h_error), float(t_error)


def _bond(scan, element, reference):
    brackets = {('Li', True): (1.4, 1.7), ('Li', False): (1.6, 1.9), ('B', False): (1.54, 1.72)}

    def slope(d):
        _, gradient = scan(diatomic(element, d))
        return (scan.result.response.reference_gradient if reference else gradient)[1, 2]

    d = brentq(slope, *brackets[element, reference], xtol=5.e-9)
    slope(d)
    return d


def _projections(result):
    """Diatomic reduced-mass controls, including the ionic translation term."""
    p = result.point
    mol = p.mol
    k = result.hessian[1, 1, 2, 2]
    if not k > 0:
        raise ValueError('expected a positive stretch curvature')
    rows = []
    for isotope in (1.007825032, 2.014101778):
        m = np.array([mol.atom_mass_list(isotope_avg=True)[0], isotope])
        ir = result.ir(mass=m)
        reduced = m.prod()/m.sum()
        omega = np.sqrt(k/(reduced*nist.AMU2AU))
        # At fixed center of mass the metal moves by -m_H/M times
        # the bond increment. Translating both nuclei adds Q times it.
        slope = result.apt[1, 2, 2] - mol.charge*m[1]/m.sum()
        intensity = slope**2/reduced * (
            np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU))
        transition = result.transition_derivative[1, 2, 2]/np.sqrt(omega*reduced*nist.AMU2AU)
        np.testing.assert_allclose(ir['frequency'], [omega*nist.HARTREE2WAVENUMBER],
                                   atol=.005, rtol=0.)
        np.testing.assert_allclose(ir['ir_intensity'], [intensity], atol=.001, rtol=0.)
        np.testing.assert_allclose(abs(ir['transition_derivative'][0, 2]),
                                   abs(transition), atol=1.e-6, rtol=0.)
        rows.append([float(ir[key][0]) for key in ('frequency', 'ir_intensity')])
    return rows


def stationary(gpu=False, geometric=False):
    """Optimize real excited states, then compare force constants and APT."""
    for atom, index, fit in [('Li', 0, False), ('B', 2, True)]:
        tic = perf_counter()
        opts = dict(fit=fit, jk=fit)
        scan = scanner(diatomic(atom, 1.6), index, gpu=gpu, **opts)
        if atom == 'Li':
            d0 = _bond(scan, atom, True)
            ground = scan.hessian(order=4)
        if geometric:
            from pyscf.geomopt import geometric_solver
            converged, mol = geometric_solver.kernel(scan, maxsteps=24, convergence_grms=2.e-7,
                                                      convergence_gmax=5.e-7)
            if not converged:
                raise RuntimeError('geometry optimization did not converge')
            scan(mol)
            d = float(np.linalg.norm(mol.atom_coords()[1]-mol.atom_coords()[0])*nist.BOHR)
        else:
            d = _bond(scan, atom, False)
        r = scan.hessian(order=4)
        h_error, t_error = covariance(r)
        if max(h_error, t_error) > 1.e-5 or np.max(abs(r.point.gradient)) > 1.e-6:
            raise ValueError('failed stationarity, translation or rotation check')
        direction = np.zeros((2, 3))
        direction[1, 2] = 1.
        data = dict(gradient_derivative=r.hessian[1, :, 2],
                    reference_gradient_derivative=r.reference_hessian[1, :, 2],
                    dipole_derivative=r.apt[1, 2], reference_dipole_derivative=r.reference_apt[1, 2],
                    transition_derivative=r.transition_derivative[1, 2])
        out = errors(r.point, data, direction, np.array([0., 0., .02]), **opts)
        if atom == 'Li':
            grid = np.linspace(8000., 58000., 1001)
            for label, excited in [('vg', None), ('ah', r)]:
                spec = ground.vibronic(excited, grid=grid, gamma=100., backend=scan.backend)
                out[label+'_e00'] = float(spec['e00'])
                out[label+'_strength'] = spec['oscillator_strength']
            out['reference_distance'] = d0
        _report(dict(molecule=atom+'H'+('+' if fit else ''), fit=fit, gpu=gpu,
                     distance=d, grad=float(np.max(abs(r.point.gradient))),
                     root=r.point.index, s2=r.point.spin_square, isotope_ir=_projections(r),
                     asymmetry=max(r.asymmetry, r.reference_asymmetry), covariance_h=h_error,
                     covariance_d=t_error, overlap=min(s.overlap for s in r.samples),
                     elapsed=perf_counter()-tic, **out))


def bent(xz):
    x, z = xz
    return gto.M(atom=f'N 0 0 0; H {x} 0 {z}; H {-x} 0 {z}',
                 basis='sto-3g', spin=1, verbose=0)


def internal_modes(result, mass):
    """Build a separate 3x3 force matrix from determinant energies only.

    Distance gradients span the internal subspace of a bent triatomic.
    Orthonormalize their mass-scaled versions, then displace in Cartesian
    space. This removes rigid motion for the chosen isotope masses.
    """
    mol = result.point.mol
    xyz = mol.atom_coords()
    i, j = np.tril_indices(3, -1)
    jac = np.einsum('ua,ux->uax', np.eye(3)[i]-np.eye(3)[j], xyz[i]-xyz[j])
    w = 1./np.sqrt(mass)[:, None]
    q, _ = np.linalg.qr((jac*w).reshape(3, -1).T)
    u = q.T.reshape(3, 3, 3)*w
    h, apt, ht = np.zeros((3, 3, 3))
    field_step = .04
    for i in range(3):
        for j in range(3):
            k, s, t = independent(result.point, u[i], field_step*np.eye(3)[j], fit=True, jk=True)
            h[i, i] = k[0]
            apt[i, j] = s[0]/field_step
            ht[i] = t
        for j in range(i):
            k, _, _ = independent(result.point, (u[i]+u[j])/np.sqrt(2.),
                                  field_step*np.eye(3)[0], fit=True, jk=True)
            h[i, j] = h[j, i] = k[0]-.5*(h[i, i]+h[j, j])
    k, c = np.linalg.eigh(h)
    if np.min(k) <= 0.:
        raise ValueError('expected a bent minimum in internal coordinates')
    omega = np.sqrt(k/nist.AMU2AU)
    nu = omega*nist.HARTREE2WAVENUMBER
    intensity = np.sum((c.T@apt)**2, axis=1) * (
        np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU))
    derivative = (c.T@ht)/np.sqrt(omega[:, None]*nist.AMU2AU)
    ir = result.ir(mass=mass)
    # Match the sign of each nondegenerate mode before comparing HT.
    modes = np.einsum('im,iax->max', c, u)
    signs = np.einsum('max,max,a->m', modes, ir['modes'], mass)
    np.testing.assert_allclose(abs(signs), 1., rtol=0., atol=1.e-6)
    return dict(frequency=ir['frequency'].tolist(), intensity=ir['ir_intensity'].tolist(),
                frequency_error=float(abs(nu-ir['frequency']).max()),
                intensity_error=float(abs(intensity-ir['ir_intensity']).max()),
                ht_error=float(abs(np.sign(signs)[:, None]*derivative-ir['transition_derivative']).max()))


def radical(gpu=False):
    """Optimize a bent NH2 radical, check three vibrations and isotope mixing."""
    start = perf_counter()
    xz = [1., .35]
    scan = scanner(bent(xz), 0, gpu=gpu, fit=True, jk=True)

    def slope(v):
        return scan(bent(v))[1][1, [0, 2]]

    solution = root(slope, xz, tol=1.e-8)
    if not solution.success:
        raise RuntimeError(solution.message)
    slope(solution.x)
    result = scan.hessian(order=4)
    grad = float(np.max(abs(result.point.gradient)))
    if grad > 1.e-7 or max(covariance(result)) > 1.e-5:
        raise ValueError('failed NH2 stationarity or covariance')
    for isotope in (1.007825032, 2.014101778):
        modes = internal_modes(result, np.array([14.003074004, 1.007825032, isotope]))
        print(json.dumps(dict(molecule='NH2', gpu=gpu, isotope=isotope,
                              xz=solution.x.tolist(), grad=grad, s2=result.point.spin_square,
                              overlap=min(s.overlap for s in result.samples),
                              elapsed=perf_counter()-start, **modes), sort_keys=True), flush=True)
        for key, tol in [('frequency_error', .01), ('intensity_error', .005), ('ht_error', 2.e-6)]:
            if not modes[key] < tol:
                raise AssertionError(f'{key} {modes[key]:.6g} >= {tol:.6g}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cpu-only', action='store_true')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--adcc', action='store_true')
    group.add_argument('--stationary', action='store_true')
    group.add_argument('--geometric', action='store_true')
    group.add_argument('--radical', action='store_true')
    args = ap.parse_args()
    if args.radical:
        radical(not args.cpu_only)
    elif args.stationary or args.geometric:
        stationary(not args.cpu_only, args.geometric)
    else:
        checks(not args.cpu_only, args.adcc)


if __name__ == '__main__':
    main()
