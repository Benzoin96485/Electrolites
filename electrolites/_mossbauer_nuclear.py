"""57Fe static nuclear Hamiltonians and magnetic dipole absorption spectra."""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.special import voigt_profile
from pyscf.data import nist

from ._population import host
from .efg_hfc import AU_BARN_TO_MHZ, FE57_EGAMMA_KEV, FE57_Q_EXCITED, _principal
from .qdpt import _spin

# Nuclear magneton divided by Planck's constant, in MHz/T.
MU_N_MHZ_T = nist.E_CHARGE/(4*np.pi*nist.PROTON_MASS)*1.e-6


def _number(x, name):
    if not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) or not np.isfinite(x):
        raise ValueError(f'{name} must be a finite real number')
    return float(x)


def _array(value, shape, name, complex_ok=False):
    x = host(value)
    if (x.shape != shape or x.dtype.kind not in ('fiu' + ('c' if complex_ok else ''))
            or not np.isfinite(x).all()):
        raise ValueError(f'{name} requires a finite {"complex" if complex_ok else "real"} '
                         f'array with shape {shape}')
    return x.astype(complex if complex_ok else float)


@dataclass(frozen=True)
class Fe57:
    """57Fe nuclear data. Magnetic moments are in nuclear magnetons.

    The 3/2 excited-state Q and gamma energy follow efg_hfc. Moments
    follow the Mössbauer Effect Data Center. See docs/M3_MOSSBAUER.md.
    """
    q_barn: float = FE57_Q_EXCITED
    gamma_kev: float = FE57_EGAMMA_KEV
    mu_ground: float = .09062
    mu_excited: float = -.1549

    def __post_init__(self):
        for key in ('q_barn', 'gamma_kev', 'mu_ground', 'mu_excited'):
            _number(getattr(self, key), key)
        if self.gamma_kev <= 0 or self.mu_ground == 0:
            raise ValueError('use a positive gamma energy and a nonzero ground moment')

    @property
    def mhz_per_mm_s(self):
        return self.gamma_kev*nist.E_CHARGE/(nist.PLANCK*nist.LIGHT_SPEED_SI)*1.e-6

    @property
    def g_ground(self):
        return self.mu_ground/.5

    @property
    def g_excited(self):
        return self.mu_excited/1.5


FE57 = Fe57()


def quadrupole(efg, *, isotope=FE57):
    """Signed 57Fe excited-state quadrupole splitting from the EFG in a.u.

    The sign follows Q Vzz. The measured separation of an isolated
    quadrupole doublet is the magnitude. Principal axes are columns.
    """
    if not isinstance(isotope, Fe57):
        raise ValueError('isotope must be a Fe57 instance')
    v = _array(efg, (3, 3), 'EFG')
    tol = 1.e-7*max(1., abs(v).max())
    if np.max(abs(v-v.T)) > tol or abs(np.trace(v)) > 3*tol:
        raise ValueError('EFG must be symmetric and traceless')
    v = .5*(v+v.T)-np.eye(3)*np.trace(v)/3
    e, axes, eta = _principal(v)
    if 0. < abs(e[2]) <= 1.e-12:
        # Preserve the homogeneous norm for very small nonzero tensors.
        eta = (e[0]-e[1])/e[2]
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    coupling = AU_BARN_TO_MHZ*isotope.q_barn*e[2]
    splitting = .5*coupling*np.sqrt(1+eta**2/3)
    speed = splitting/isotope.mhz_per_mm_s
    return dict(V=v, principal=e, axes=axes, eta=eta, isotope=isotope,
                coupling_MHz=coupling, dEQ_MHz=splitting, dEQ_mm_s=speed,
                abs_dEQ_mm_s=abs(speed))


def _sign_tolerance(value):
    tol = _number(value, 'sign_tol')
    if tol < 0.:
        raise ValueError('use nonnegative sign_tol')
    return tol


def quadrupole_gradient(efg, derivative, *, isotope=FE57, sign_tol=1.e-6):
    """Differentiate 57Fe splitting along one or more Cartesian EFG changes.

    Both arguments use atomic units for the EFG. The derivative array
    ends in (3, 3) and may have any leading perturbation axes. Returns
    derivatives of the signed splitting and its magnitude in mm/s per
    perturbation unit. The principal-value gap and sign_tol are in EFG
    atomic units. See docs/M3_MOSSBAUER_GRAD.md for singular cases.
    """
    site = quadrupole(efg, isotope=isotope)
    dv = host(derivative)
    if dv.shape[-2:] != (3, 3):
        raise ValueError('EFG derivatives must end in (3, 3)')
    dv = _array(dv, dv.shape, 'EFG derivatives')
    tol = _sign_tolerance(sign_tol)
    v = site['V']
    norm = np.linalg.norm(v)
    _, second, largest = abs(site['principal'])
    gap = largest-second
    if isotope.q_barn == 0.:
        signed = magnitude = np.zeros(dv.shape[:-2])
        status = 'zero_moment'
    elif norm == 0.:
        signed = magnitude = None
        status = 'zero_efg'
    else:
        # |Delta| = |Q| C ||V||_F / sqrt(6). The contraction with V
        # automatically removes antisymmetric and trace components of dV.
        scale = abs(isotope.q_barn)*AU_BARN_TO_MHZ/(np.sqrt(6.)*isotope.mhz_per_mm_s)
        magnitude = scale*np.einsum('ij,...ij->...', v/norm, dv)
        if gap <= max(tol, 64*np.finfo(float).eps*norm):
            signed = None
            status = 'ambiguous_sign'
        else:
            signed = np.sign(site['dEQ_mm_s'])*magnitude
            status = 'regular'
    return dict(d_dEQ_mm_s=signed, d_abs_dEQ_mm_s=magnitude,
                vzz_abs_gap=gap, splitting_status=status)


def field_from_hfc(a_mhz, spin, *, isotope=FE57):
    """Effective nuclear field in tesla for a specified electronic spin expectation.

    Use the 57Fe ground-state hfc tensor in MHz with H/h = S . A . I.
    Include each contribution once when adding external or other fields.
    """
    if not isinstance(isotope, Fe57):
        raise ValueError('isotope must be a Fe57 instance')
    a = _array(a_mhz, (3, 3), 'hyperfine tensor')
    s = _array(spin, (3,), 'electronic spin')
    return -(a.T @ s)/(isotope.g_ground*MU_N_MHZ_T)


def _hamiltonians(isotope, v, field):
    """Nuclear energies divided by h in MHz. Both spins use the same laboratory frame."""
    g, e = _spin(.5), _spin(1.5)
    hg = -isotope.g_ground*MU_N_MHZ_T*np.einsum('...a,aij->...ij', field, g)
    he = -isotope.g_excited*MU_N_MHZ_T*np.einsum('...a,aij->...ij', field, e)
    # e Q sum(V_ab I_a I_b)/(2 I (2 I - 1)) with I = 3/2.
    he += isotope.q_barn*AU_BARN_TO_MHZ/6*np.einsum('...ab,aij,bjk->...ik', v, e, e)
    return hg, he


def _levels(p, field):
    hg, he = _hamiltonians(p['isotope'], p['V'], field)
    return np.linalg.eigh(hg), np.linalg.eigh(he)


def _m1():
    # <1/2,m; 1,q | 3/2,M> for q=+1,0,-1 in descending M,m.
    plus = np.array([[1., 0.], [0., np.sqrt(1/3)], [0., 0.], [0., 0.]])
    minus = plus[::-1, ::-1]
    zero = np.eye(4, 2, k=-1)*np.sqrt(2/3)
    return np.stack(((minus-plus)/np.sqrt(2.), 1j*(plus+minus)/np.sqrt(2.), zero))


def _projector(direction, polarization):
    # Magnetic dipole radiation couples to the magnetic vector n x epsilon.
    if direction is None:
        if polarization is not None:
            raise ValueError('polarization needs a propagation direction')
        return np.eye(3)/3
    n = _array(direction, (3,), 'direction')
    if abs(np.linalg.norm(n)-1.) > 1.e-9:
        raise ValueError('direction must be a unit vector')
    if polarization is None:
        # Sum of the two orthogonal modes, divided by two.
        return (np.eye(3)-np.outer(n, n))/2
    pol = _array(polarization, (3,), 'polarization', complex_ok=True)
    if abs(np.linalg.norm(pol)-1.) > 1.e-9 or abs(n @ pol) > 1.e-9:
        raise ValueError('polarization must be a transverse unit vector')
    h = np.cross(n, pol)
    return np.outer(h.conj(), h)


def _populations(energy, temperature):
    if temperature is None:
        return np.full_like(energy, .5)
    t = _number(temperature, 'temperature')
    if t < 0.:
        raise ValueError('temperature must be nonnegative')
    gap = energy-energy.min(axis=-1, keepdims=True)
    if t == 0.:
        return (gap == 0.)/np.count_nonzero(gap == 0., axis=-1, keepdims=True)
    p = np.exp(-gap*(1.e6*nist.PLANCK/nist.BOLTZMANN)/t)
    return p/p.sum(axis=-1, keepdims=True)


def _site(site, field_t, shift_mm_s, isotope):
    if isinstance(site, dict):
        if field_t is None:
            field_t = site.get('field_t')
        if isotope is None:
            isotope = site.get('isotope', FE57)
        if shift_mm_s is None:
            shift_mm_s = site.get('isomer_shift_mm_s', site.get('shift_mm_s'))
            if shift_mm_s is None:
                raise ValueError('uncalibrated site, supply shift_mm_s for the line center')
        site = site['V']
    if isotope is None:
        isotope = FE57
    center = 0. if shift_mm_s is None else _number(shift_mm_s, 'shift_mm_s')
    field = np.zeros(3) if field_t is None else _array(field_t, (3,), 'field_t')
    p = quadrupole(site, isotope=isotope)
    return p, field, center


def _transitions(p, field, projector, temperature):
    (eg, ug), (ee, ue) = _levels(p, field)
    population = _populations(eg, temperature)
    t = ue.conj().swapaxes(-2, -1)[..., None, :, :] @ _m1() @ ug[..., None, :, :]
    weights = np.einsum('...afg,...ab,...bfg->...fg', t.conj(), projector, t).real
    return eg, ee, population, np.maximum(0., weights)*population[..., None, :]


def _group(p, center, nu, weights):
    order = np.argsort(nu.ravel())
    pos, weight = nu.ravel()[order], weights.ravel()[order]
    starts = np.r_[0, 1+np.flatnonzero(np.diff(pos) > 1.e-10)]
    grouped = np.add.reduceat(weight, starts)
    keep = grouped > 1.e-15
    avg = np.add.reduceat(pos*weight, starts)[keep]/grouped[keep]
    return dict(p, shift_mm_s=center, velocity_mm_s=center+avg/p['isotope'].mhz_per_mm_s,
                strength=grouped[keep]/grouped[keep].sum())


def lines(site, *, shift_mm_s=None, field_t=None, direction=None,
          polarization=None, temperature=None, isotope=None):
    """Static thin-absorber 57Fe sticks for a site from analyze or a 3x3 EFG in a.u.

    With a raw EFG the default center is zero. For an uncalibrated site
    pass shift_mm_s explicitly, e.g. 0. for relative energies. field_t is
    the total local field vector in tesla in the EFG coordinate system.
    It defaults to the site's hyperfine field if supplied, else zero.
    direction=None averages a powder with a fixed relative field and EFG.
    A direction selects an oriented sample and polarization can specify a
    complex electric polarization. Temperature (K) sets ground-state
    nuclear populations, equal by default. Positive velocities correspond
    to higher photon energy at the absorber.

    velocity_mm_s and strength combine coincident transitions. Strengths
    sum to one. area gives the relative integrated strength before
    normalization (2/3 for equal populations). transition_MHz and
    transition_strength retain all eight
    transitions in (excited, ground) eigenstate order before grouping.
    """
    p, field, center = _site(site, field_t, shift_mm_s, isotope)
    eg, ee, pop, w = _transitions(p, field, _projector(direction, polarization), temperature)
    nu = ee[:, None]-eg
    return dict(_group(p, center, nu, w), field_t=field, populations=pop,
                ground_MHz=eg, excited_MHz=ee, transition_MHz=nu, area=w.sum(),
                transition_strength=w/w.sum())


def _powder_projector(projector, axis, b):
    """Average the beam projector over rotations around the applied field.

    The longitudinal scalar, transverse trace and axial antisymmetric
    part are the only invariants of this SO(2) average. The last term
    retains circular dichroism for a polarized beam.
    """
    parallel = (axis @ projector @ axis).real
    helicity = axis @ projector.imag[[2, 0, 1], [1, 2, 0]]
    bb = b[:, :, None]*b[:, None, :]
    return (parallel*bb+.5*(1-parallel)*(np.eye(3)-bb)
            + 1j*helicity*np.cross(np.eye(3), b[:, None, :]))


def _orientations(internal, applied_field_t, direction, polarization, order):
    if not isinstance(order, Integral) or isinstance(order, bool) or order < 2:
        raise ValueError('order must be an integer of at least two')
    applied = _array(applied_field_t, (3,), 'applied_field_t')
    projector = _projector(direction, polarization)
    magnitude = np.linalg.norm(applied)
    if magnitude == 0.:
        b, weight, projectors = np.zeros((1, 3)), np.ones(1), np.eye(3)[None]/3
    else:
        z, wz = np.polynomial.legendre.leggauss(order)
        phi = np.arange(2*order)*np.pi/order
        z = np.repeat(z, len(phi))
        weight = np.repeat(wz, len(phi))/(2*len(phi))
        r = np.sqrt(1-z**2)
        phi = np.tile(phi, order)
        b = np.column_stack((r*np.cos(phi), r*np.sin(phi), z))
        projectors = _powder_projector(projector, applied/magnitude, b)
    fields = internal+magnitude*b
    return fields, weight, projectors, applied


def powder(site, applied_field_t, *, internal_field_t=None, shift_mm_s=None,
           direction=(0., 0., 1.), polarization=None, temperature=None,
           isotope=None, order=16):
    """Random powder in a laboratory-fixed external field.

    applied_field_t and the incident beam are in the laboratory frame.
    The EFG and any internal_field_t rotate with each crystallite.
    By default the internal field is the site's field_t if present, else
    zero. The internal field is frozen. Field-induced electronic response
    and domain realignment require separate physical models.

    The powder average integrates the applied-field direction on
    an order by 2*order Gauss-Legendre/azimuth grid and the remaining
    rotation analytically. Check convergence of the broadened spectrum
    in order. For a powder with no applied field use lines() directly.
    """
    p, internal, center = _site(site, internal_field_t, shift_mm_s, isotope)
    fields, weight, projectors, applied = _orientations(internal, applied_field_t, direction,
                                                        polarization, order)
    eg, ee, _, w = _transitions(p, fields, projectors, temperature)
    nu = ee[:, :, None]-eg[:, None, :]
    # Preserve changes in total line area from nuclear polarization until
    # all orientations have been integrated.
    w *= weight[:, None, None]
    return dict(_group(p, center, nu, w), internal_field_t=internal,
                applied_field_t=applied, order=order, area=w.sum())


def _profile_grid(grid_mm_s, fwhm_mm_s, gaussian_fwhm_mm_s):
    x = host(grid_mm_s)
    if x.ndim != 1 or not x.size or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError('grid_mm_s must be a nonempty finite real vector')
    gamma = .5*_number(fwhm_mm_s, 'fwhm_mm_s')
    sigma = _number(gaussian_fwhm_mm_s, 'gaussian_fwhm_mm_s')/np.sqrt(8*np.log(2.))
    if min(gamma, sigma) < 0 or gamma+sigma <= 0:
        raise ValueError('widths must be nonnegative with at least one positive width')
    return x.astype(float, copy=False), gamma, sigma


def spectrum(sticks, grid_mm_s, *, fwhm_mm_s=.194, gaussian_fwhm_mm_s=0., weights=None):
    """Unit-area thin-absorber intensity per mm/s, optionally mixing multiple sites.

    fwhm_mm_s is the combined Lorentzian FWHM of source and absorber.
    The default .194 mm/s is the natural two-line width. A nonzero
    Gaussian FWHM gives a Voigt profile. weights are nonnegative relative
    site areas including any recoilless fractions, equal by default.
    """
    x, gamma, sigma = _profile_grid(grid_mm_s, fwhm_mm_s, gaussian_fwhm_mm_s)
    items = [sticks] if isinstance(sticks, dict) else list(sticks)
    if not items:
        raise ValueError('provide at least one site')
    w = np.ones(len(items)) if weights is None else _array(weights, (len(items),), 'weights')
    if w.min() < 0 or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError('weights must be nonnegative with finite positive sum')
    out = np.zeros(len(x))
    for area, item in zip(w/w.sum(), items):
        positions = host(item['velocity_mm_s'])
        if positions.ndim != 1 or not positions.size:
            raise ValueError('supply a vector of line positions')
        positions = _array(positions, positions.shape, 'velocity_mm_s')
        fractions = _array(item['strength'], positions.shape, 'strength')
        if fractions.min() < 0 or abs(fractions.sum()-1) > 1.e-9:
            raise ValueError('line strengths must be nonnegative and sum to one per site')
        for v, f in zip(positions, fractions):
            out += area*f*voigt_profile(x-v, sigma, gamma)
    return out
