"""Harmonic absorption and fluorescence of one electronic transition.

Spectral inputs are in cm^-1. The dipole and all electronic inputs are in
atomic units. See docs/M3_VIBRONIC.md for units and sign conventions.
"""
import numpy as np
from pyscf.data import nist
from scipy.signal import zoom_fft
from scipy.special import spherical_jn

from . import _vibronic as vib
from ._population import host
from .vibrations import _positive, _real

__all__ = ['spectrum', 'from_td', 'vertical_gradient', 'adiabatic_hessians']

_KT = nist.BOLTZMANN*vib._WN/nist.HARTREE2J
_OSC = 2/(3*vib._WN)
_RATE = (4/3)*nist.ALPHA**3*nist.HARTREE2J/(nist.HBAR*vib._WN**3)
# Integrated cross section in cm per molecule, converted to L mol^-1 cm^-2.
_EPS = np.pi*nist.ALPHA**2*nist.BOHR_SI*nist.AVOGADRO/(10*np.log(10.))


def _check_backend(backend):
    if backend not in ('cpu', 'gpu'):
        raise ValueError("spectral backend must be 'cpu' or 'gpu'")


def _moment(values, shape, name):
    x = host(values)
    x = np.asarray(x, dtype=complex if np.iscomplexobj(x) else float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'expected finite {name} with shape {shape}')
    return x


def _pack(x):
    # Real vibrational wavefunctions make the real and imaginary electronic
    # components two independent squares, including their own FC-HT cross terms.
    return np.concatenate((x.real, x.imag), axis=-1)


def _check_origin(origin):
    if origin not in ('ground', 'excited'):
        raise ValueError("dipole_origin must be 'ground' or 'excited'")


def _products(values, linear, cov, paired):
    """Contract affine moments, preserving the *same* time phase on both sides.

    For chiroptics the two real blocks represent the electric and phase-
    shifted magnetic moments. Accumulate both squares and the signed
    interference in one pass over the oscillator covariance.
    """
    def product(a, b, da, db):
        if cov.ndim == 2:  # diagonal covariance of parallel modes
            connected = cov @ (da*db).sum(axis=1)
        else:
            connected = np.einsum('tij,ij->t', cov, da @ db.T)
        return (a*b).sum(axis=1)+connected

    if not paired:
        return product(values, values, linear, linear)[:, None]
    a, b = np.hsplit(values, 2)
    da, db = np.hsplit(linear, 2)
    return np.column_stack((product(a, a, da, da), product(b, b, db, db), product(a, b, da, db)))


def _parallel(t, freq, k, mu, deriv, kt, paired=False):
    """Displaced oscillators with equal curvatures. Only O(modes) work per time."""
    q = np.exp(-freq/kt) if kt else np.zeros_like(freq)
    z = np.exp(-1j*np.outer(t, freq))
    delta = z-1
    vacuum = np.exp((delta+q*delta.conj()) @ (.5*k**2/(1-q)))
    if deriv is None:
        fc = vacuum*(mu @ mu)
        return np.column_stack((fc, fc.conj()))

    def strength(zg, ze):
        # First and connected second moments of the dimensionless ground
        # coordinates between the two dipole insertions.
        mean = (1+(zg-ze)/(1-q))*(.5*k)
        cov = .5*(zg+ze)/(1-q)
        return _products(mu+mean @ deriv, deriv, cov, paired)

    absorption = vacuum[:, None]*strength(q*z.conj(), z)
    emission = vacuum.conj()[:, None]*strength(z.conj(), q*z)
    return np.column_stack((absorption, emission, vacuum, vacuum.conj()))


def _mixed(t, ground, excited, overlap, mu, deriv, kt, paired=False):
    """Joint generating function of squared ground/excited vibrational overlaps."""
    a2, cross, d2, a, b, log_c2 = overlap
    matrix = np.block([[a2, cross], [cross.T, d2]])
    bias = np.r_[a, b]
    phase = np.exp(1j*np.outer(t, np.r_[ground, -excited]))
    if deriv is not None:
        # Acting with x_g=(a_g+a_g^dagger)/sqrt(2) on the generating
        # function contributes an affine factor in the two sets of variables.
        origin = mu + a @ deriv/np.sqrt(2.)
        linear = np.vstack((np.eye(len(a))+a2, cross.T)) @ deriv/np.sqrt(2.)
    count = 3 if paired else 1
    result = np.empty((len(t), 2 if deriv is None else 2*count+2), dtype=complex)
    for col, freq in enumerate((ground, excited)):
        # Absorption populates the ground surface. Emission populates the
        # excited one. The same overlap matrix serves both directions.
        q = np.exp(-freq/kt) if kt else np.zeros_like(freq)
        z = phase.copy()
        z[:, col*len(freq):(col+1)*len(freq)] *= q
        vacuum, mean, minus = vib.gaussian(z, matrix, bias, log_c2+np.log1p(-q).sum())
        if deriv is None:
            result[:, col] = vacuum*(mu @ mu)
        else:
            result[:, col-2] = vacuum
            plus = np.linalg.inv(np.eye(len(bias)) + z[:, :, None]*matrix)
            cov = .5*(minus+plus)*z[:, None, :]
            products = _products(origin+mean @ linear, linear, cov, paired)
            result[:, col*count:(col+1)*count] = vacuum[:, None]*products
    return result


def _fourier(t, corr, detuning, width, *, complex_output=False):
    """Fourier integral at the requested detunings without rounding to FFT bins."""
    m = len(detuning)
    step = (detuning[-1]-detuning[0])/(m-1)
    out = np.empty((m, corr.shape[1]), dtype=complex if complex_output else float)
    uniform = np.allclose(np.diff(detuning), step, rtol=1e-11, atol=1e-10)
    if uniform and m >= 64:
        # Each Gauss node within a panel generates a uniform time series.
        # Apply a chirp z-transform and restore that node's time offset.
        nodes = t.shape[1]
        series = corr.reshape(len(t), nodes, -1)
        for start in range(0, m, 8192):
            sl = slice(start, start+8192)
            x = detuning[sl]
            z = zoom_fft(series, [-x[0], -x[0]-len(x)*step], m=len(x),
                         fs=2*np.pi/width, axis=0)
            values = np.einsum('ij,ijk->ik', np.exp(1j*np.outer(x, t[0])), z)
            out[sl] = values if complex_output else values.real
    else:
        block = max(1, 524288//t.size)
        for start in range(0, m, block):
            sl = slice(start, start+block)
            values = np.exp(1j*np.outer(detuning[sl], t.ravel())) @ corr
            out[sl] = values if complex_output else values.real
    return out


def _moments(t, corr, grid, e00, count, *, xp=np):
    """Integrate photon weights over the window, independently of the grid spacing."""
    # Expand nu and nu^3 in Legendre polynomials on the requested interval.
    # The transform of P_l on [-1,1] is 2 i^l j_l, regular even at t=0.
    lo, hi = grid[0], grid[-1]
    c, h = (lo+hi)/2, (hi-lo)/2
    scale = 2*h*xp.exp(1j*(c-e00)*t)
    if xp is np:
        j0, j1, j2, j3 = (spherical_jn(order, h*t) for order in range(4))
    else:
        from . import _vibronic_gpu
        j0, j1, j2, j3 = _vibronic_gpu.spherical_jn(h*t)
    first = scale*(c*j0 + 1j*h*j1)
    third = scale*((c**3+c*h*h)*j0 + 3j*h*(c*c+h*h/5)*j1
                   - 2*c*h*h*j2 - .4j*h**3*j3)
    return xp.column_stack((_OSC*(first @ corr[:, :count]).real,
                            _RATE*(third @ corr[:, count:2*count]).real))


def _integrate(ground, excited, k, mu, overlap, deriv, e00, grid, kt, gamma, sigma, *,
               paired=False, backend='cpu', unweighted=False):
    count = 3 if paired else 1
    stop = 70/(gamma + np.hypot(gamma, np.sqrt(70.)*sigma))
    detuning = grid-e00
    span = np.max(abs(detuning)) + (2+.5*k @ k)*max(ground.max(), excited.max()) + gamma + sigma
    panels = max(4, int(np.ceil(stop*span/16)))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    n = len(k)
    xp = np
    if backend == 'gpu':
        from . import _vibronic_gpu as gpu
        xp = gpu.cp
        correlation = gpu.trace(ground, excited, k, mu, overlap, deriv, kt, paired=paired)
        transform = gpu.fourier(detuning)
        nodes, weights = xp.asarray(nodes), xp.asarray(weights)
        # Bound each time-dependent mode vector or two-leg matrix to 64 MiB.
        block = max(1, 4194304//(n if overlap is None else 4*n*n))
    else:
        block = max(1, 262144//n if overlap is None else 65536//(n*n))
    atol = 1.e-11 if unweighted else xp.asarray([1.e-12, 1.e-5])
    previous = None
    while panels <= 65536:
        width = stop/panels
        t = width*(xp.arange(panels)[:, None]+.5*(1+nodes))
        times = t.ravel()
        corr = xp.empty((t.size, 2 if deriv is None else 2*count+2), dtype=complex)
        for start in range(0, t.size, block):
            sl = slice(start, start+block)
            if xp is not np:
                corr[sl] = correlation(times[sl])
            elif overlap is None:
                corr[sl] = _parallel(times[sl], ground, k, mu, deriv, kt, paired)
            else:
                corr[sl] = _mixed(times[sl], ground, excited, overlap, mu, deriv, kt, paired)
        damping = xp.exp(-gamma*t-.5*(sigma*t)**2)
        corr *= ((width/(2*np.pi))*damping*weights).reshape(-1, 1)
        if xp is np:
            density = _fourier(t, corr, detuning, width)
        else:
            density = gpu.density(transform, t, corr, width, len(grid))
        if unweighted:
            # Charged spectral weight is the zeroth moment, with no
            # photon-energy factor. Integrate over the entire window
            # analytically at each time node even for a sparse grid.
            lo, hi = detuning[0], detuning[-1]
            phase = xp.exp(.5j*(hi+lo)*times)
            window = (hi-lo)*phase*xp.sinc(.5*(hi-lo)*times/np.pi)
            moments = (window @ corr[:, :count]).real[None, :]
        else:
            moments = _moments(times, corr, grid, e00, count, xp=xp)
        if previous is not None:
            old, integrals = previous
            scale = xp.max(abs(density), axis=0)
            profiles_ok = xp.all(abs(density-old) <= 1.e-13+1.e-9*scale)
            integrals_ok = xp.all(abs(moments-integrals) <= atol+1.e-9*abs(integrals))
            if profiles_ok & integrals_ok:
                if paired:
                    return host(density), host(moments), t.size
                return host(xp.maximum(density, 0.)), host(xp.maximum(moments[0], 0.)), t.size
        previous = density, moments
        panels *= 2
    raise RuntimeError('vibronic quadrature failed to converge within 1048576 points')


def _grid(grid):
    grid = _real(grid, 'grid')
    if grid.ndim != 1 or len(grid) < 2 or grid[0] < 0 or np.any(np.diff(grid) <= 0):
        raise ValueError('expected at least two strictly increasing, nonnegative wavenumbers')
    return grid


def spectrum(frequency, displacement, e00, transition_dipole, *, grid,
             temperature=298.15, gamma=50., sigma=0., excited_frequency=None,
             duschinsky=None, dipole_derivative=None, dipole_origin='ground', backend='cpu'):
    """Thermal absorption and spontaneous emission in vacuum on a wavenumber grid.

    Use Q_g = J Q_e + K, displacement = sqrt(omega_g)*K in atomic units.
    The transition dipole is at the ground or excited minimum, selected by
    dipole_origin. Linear derivatives at that point are in a.u. per
    dimensionless ground coordinate, shape (mode, xyz). The moment and its
    derivative can be complex and must share an electronic phase.
    gamma is Lorentz HWHM and sigma Gaussian standard deviation in cm^-1.

    absorption is molar absorptivity (L/mol/cm), fluorescence is emitted
    power (W per cm^-1) and rate_density is photons/s per cm^-1. Integrated
    oscillator_strength and radiative_rate (s^-1) cover the grid endpoints.
    backend='gpu' evaluates the thermal correlations, Fourier scans and
    finite-window moments with CuPy. Returned arrays are NumPy arrays.
    See docs/M3_VIBRONIC.md for the finite-window convention.
    """
    _check_backend(backend)
    ground, excited, k, overlap = vib.harmonic_modes(frequency, displacement, excited_frequency, duschinsky)
    mu = _moment(transition_dipole, (3,), 'transition dipole')
    e00 = _positive(e00, '0-0 energy')
    gamma, sigma = vib._widths(gamma, sigma)
    temperature = vib._nonnegative(temperature, 'temperature')
    grid = _grid(grid)
    _check_origin(dipole_origin)
    deriv = None
    intercept = mu
    if dipole_derivative is not None:
        deriv = _moment(dipole_derivative, (len(k), 3), 'transition dipole derivative')
        if dipole_origin == 'excited':
            intercept = mu-k @ deriv
    slope = deriv
    if np.iscomplexobj(mu) or np.iscomplexobj(deriv):
        intercept = _pack(intercept)
        if deriv is not None:
            slope = _pack(deriv)
    density, (strength, rate), points = _integrate(
        ground, excited, k, intercept, overlap, slope, e00, grid, _KT*temperature, gamma, sigma,
        backend=backend)
    photons = _RATE*grid**3
    power = photons*grid*(nist.HARTREE2J/vib._WN)
    osc = _OSC*grid*density[:, 0]
    result = dict(grid=grid, e00=e00, mode_frequency=ground, excited_frequency=excited,
                  displacement=k, transition_dipole=mu, dipole_origin=dipole_origin, gamma=gamma, sigma=sigma,
                  temperature=temperature, quadrature_points=points, spectral_backend=backend,
                  oscillator_density=osc, absorption=_EPS*osc,
                  rate_density=photons*density[:, 1], fluorescence=power*density[:, 1],
                  oscillator_strength=float(strength), radiative_rate=float(rate))
    if deriv is not None:
        density[:, 2:] *= np.vdot(mu, mu).real
        result.update(dipole_derivative=deriv, absorption_fc=_EPS*_OSC*grid*density[:, 2],
                      fluorescence_fc=power*density[:, 3])
        for key in ('absorption', 'fluorescence'):
            result[key+'_ht'] = result[key]-result[key+'_fc']
    return result


def _evaluate(model, info, grid, temperature, gamma, sigma, dipole_derivative, dipole_origin, backend):
    result = spectrum(**model, grid=grid, temperature=temperature, gamma=gamma, sigma=sigma,
                      dipole_derivative=dipole_derivative, dipole_origin=dipole_origin, backend=backend)
    result.update(info)
    return result


def vertical_gradient(mol, hessian, excitation_energy, gradient, transition_dipole, *,
                      grid, mass=None, cutoff=0., temperature=298.15, gamma=50., sigma=0.,
                      dipole_derivative=None, dipole_origin='ground', backend='cpu'):
    """Use the total excited-state gradient at a ground minimum and its ground Hessian."""
    _check_backend(backend)
    model, info = vib.gradient_model(mol, hessian, excitation_energy, gradient,
                                    transition_dipole, mass, cutoff)
    return _evaluate(model, info, grid, temperature, gamma, sigma, dipole_derivative, dipole_origin, backend)


def adiabatic_hessians(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                       transition_dipole, *, grid, mass=None, temperature=298.15,
                       gamma=50., sigma=0., dipole_derivative=None, dipole_origin='ground', backend='cpu'):
    """Align two Cartesian minima, apply the zero-point shift and mix their modes.

    adiabatic_energy is the electronic gap in Hartree, excluding zero-point
    energies. Atoms must have the same ordering. Use the ground dipole frame.
    """
    _check_backend(backend)
    model, info = vib.adiabatic_model(mol, hessian, excited_mol, excited_hessian, adiabatic_energy,
                                      transition_dipole, mass)
    return _evaluate(model, info, grid, temperature, gamma, sigma, dipole_derivative, dipole_origin, backend)


def _electric_model(td, state, hessian, mass, cutoff, dipole_derivative, ht_step, dipole_origin,
                    **surface):
    """Build the shared real electronic transition and optionally track its normal derivatives."""
    _check_origin(dipole_origin)
    if ht_step is not None:
        ht_step = _positive(ht_step, 'ht_step')
        if dipole_derivative is not None:
            raise ValueError('choose either ht_step or dipole_derivative')
    elif dipole_origin != 'ground':
        raise ValueError('a displaced electronic reference requires ht_step')
    model, info = vib.td_model(td, state, hessian, mass, cutoff, **surface)
    if ht_step is not None:
        from ._vibronic_ht import normal_derivative
        center = model['displacement'] if dipole_origin == 'excited' else None
        dipole_derivative, tracking = normal_derivative(
            td, state, model['frequency'], info['modes'], ht_step, center)
        info.update(tracking)
        if center is not None:
            model['transition_dipole'] = info.pop('ht_center_dipole')
    return model, info, dipole_derivative


def from_td(td, state=1, *, grid, hessian=None, mass=None, cutoff=0.,
            temperature=298.15, gamma=50., sigma=0., dipole_derivative=None, ht_step=None,
            dipole_origin='ground', spectral_backend='cpu'):
    """Vertical-gradient spectra from one converged TDA or TDHF/TDDFT root.

    Use one-based state indices. Electronic response and the optional native
    Hessian run on the SCF backend. Normal-mode analysis runs on the host.
    spectral_backend='gpu' selects only the subsequent spectral integration.
    Set ht_step to a positive dimensionless displacement to evaluate linear
    Herzberg-Teller terms by central differences at the ground minimum or
    the estimated excited minimum (dipole_origin='excited').
    """
    _check_backend(spectral_backend)
    model, info, dipole_derivative = _electric_model(
        td, state, hessian, mass, cutoff, dipole_derivative, ht_step, dipole_origin)
    return _evaluate(model, info, grid, temperature, gamma, sigma, dipole_derivative, dipole_origin,
                     spectral_backend)
