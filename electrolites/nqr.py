"""Nuclear quadrupole resonance of independent static sites.

Exact spin diagonalization, zero-field and Zeeman powder spectra, and
selective coherent RF nutation. Units are MHz, tesla, microseconds and
kelvin. See docs/M3_NQR_SPECTRA.md for normalization and conventions.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import charge
from pyscf.data.nucprop import ISOTOPE_GYRO

from . import aniso, aniso_hyperfine_epr as hf
from .aniso_endor import _scalar
from .aniso_ins import _real
from .aniso_nuclear_bath import MU_N_MHZ_T, _integer

__all__ = ['Nucleus', 'Spectrum', 'Nutation']

_MHZ_TO_K = 1.e6*nist.PLANCK/nist.BOLTZMANN
_EPS = np.finfo(float).eps


def _vector(v, label, *, unit=False, phasor=False):
    a = np.asarray(v)
    if a.shape != (3,) or a.dtype.kind not in ('fiuc' if phasor else 'fiu') or not np.isfinite(a).all():
        raise ValueError(f'invalid {label}')
    if unit and abs(np.linalg.norm(a)-1.) > 1.e-10:
        raise ValueError(f'{label} must have unit norm')
    return a.astype(complex if phasor else float)


def _directions(order):
    """Positive spherical quadrature with order Gauss latitudes."""
    n = _integer(order, 'order', 2)
    z, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2*n)*(np.pi/n)
    xy = np.sqrt(1-z*z)[:, None]
    points = np.stack([xy*np.cos(phi), xy*np.sin(phi), np.broadcast_to(z[:, None], (n, 2*n))],
                      axis=-1).reshape(-1, 3)
    return points, np.repeat(w/(4*n), 2*n)


def _powder_polarization(directions, phasor):
    """Average e e^H over the remaining azimuth about the static field."""
    f = abs(phasor[2])**2
    helicity = 2*(phasor[0].conj()*phasor[1]).imag
    nn = directions[:, :, None]*directions[:, None, :]
    # Rows of the cross-product matrix are n x e_i transposed with a minus sign.
    axial = np.cross(np.eye(3), directions[:, None, :])
    return f*nn+.5*(1.-f)*(np.eye(3)-nn)+.5j*helicity*axial


def _populations(energies, temperature):
    beta = _MHZ_TO_K/_scalar(temperature, 'temperature_k', positive=True)
    log = -beta*(energies-energies[..., :1])
    z = np.exp(log).sum(axis=-1, keepdims=True)
    return np.exp(log)/z, np.expm1(log)/z, beta


def _group(x, weight, thermal, tolerance):
    """Combine equal gaps, including contributions from different doublets."""
    indices = np.argsort(x)
    x, weight, thermal = x[indices], weight[indices], thermal[indices]
    if not len(x):
        return Spectrum(x, weight, thermal)
    first = np.r_[0, np.nonzero(np.diff(x) > tolerance)[0]+1]
    summed = np.add.reduceat(weight, first)
    return Spectrum(np.add.reduceat(x*weight, first)/summed, summed, np.add.reduceat(thermal, first))


@dataclass(frozen=True)
class Spectrum:
    """Positive gaps, RF strengths, and strengths times population differences.

    Both strength and absorption are in (MHz/T)^2, with powder weights
    already included where applicable. Multiply absorption by frequency
    for relative absorbed power at fixed RF field amplitude.
    """
    frequency_mhz: np.ndarray
    strength: np.ndarray
    absorption: np.ndarray

    def curve(self, frequency_mhz, *, fwhm_mhz, shape='lorentzian', power=False):
        """Area-normalized lines in a linear frequency sweep."""
        f = np.atleast_1d(_real(frequency_mhz, 'frequency_mhz'))
        width = _scalar(fwhm_mhz, 'fwhm_mhz', positive=True)
        if f.ndim != 1 or shape not in ('lorentzian', 'gaussian'):
            raise ValueError('give a frequency vector and lorentzian or gaussian shape')
        y = np.zeros_like(f)
        weight = self.absorption*self.frequency_mhz if power else self.absorption
        block = max(1, 2**20//len(f))
        for start in range(0, len(weight), block):
            sl = slice(start, start+block)
            u = (f[:, None]-self.frequency_mhz[sl])*(2/width)
            if shape == 'lorentzian':
                kernel = 2/(np.pi*width)/(1+u*u)
            else:
                kernel = 2*np.sqrt(np.log(2)/np.pi)/width*np.exp(-np.log(2)*u*u)
            y += kernel @ weight[sl]
        return y


@dataclass(frozen=True)
class Nutation:
    """Selective, resonant post-pulse phasor in MHz/T for each RF amplitude."""
    frequency_mhz: float
    amplitude_mhz_t: np.ndarray
    nearest_detuning_mhz: float
    max_drive_mhz: float

    def magnetization(self, density_m3):
        """Complex magnetization in A/m for uniform spin density in m^-3."""
        density = _scalar(density_m3, 'density_m3', nonnegative=True)
        return self.amplitude_mhz_t*(1.e6*nist.PLANCK*density)

    def signal(self, delay_us):
        """Real free induction in MHz/T, indexed [RF amplitude, acquisition time]."""
        t = np.atleast_1d(_real(delay_us, 'delay_us'))
        if t.ndim != 1 or np.any(t < 0.):
            raise ValueError('give a nonnegative delay vector')
        return (self.amplitude_mhz_t[:, None]*np.exp(-2j*np.pi*self.frequency_mhz*t)).real


class Nucleus:
    """One quadrupolar site with signed cyclic gamma and the tensor in I.Q.I.

    shielding_ppm has indices [B, magnetic moment]. It acts on both the
    static field and weak RF field in the frequency-independent limit.
    """

    def __init__(self, spin, gamma_mhz_t, q_mhz, *, shielding_ppm=0.):
        if hf._dimension(spin) < 3:
            raise ValueError('a quadrupolar nucleus requires spin >= 1')
        self.spin = float(spin)
        self.gamma_mhz_t = _scalar(gamma_mhz_t, 'gamma_mhz_t')
        if not self.gamma_mhz_t:
            raise ValueError('magnetic excitation requires nonzero gamma')
        self.q_mhz = hf._tensor(q_mhz, 'quadrupole tensor', symmetric=True)
        self.shielding_ppm = hf._tensor(shielding_ppm, 'shielding_ppm')
        s = aniso._spin(spin)
        self._h = hf._quadratic(s, self.q_mhz, 'quadrupole tensor')
        effective = self.gamma_mhz_t*(np.eye(3)-1.e-6*self.shielding_ppm)
        self._moment = np.einsum('ab,bij->aij', effective, s)

    @classmethod
    def principal(cls, spin, gamma_mhz_t, cq_mhz, eta=0., *, axes=None, shielding_ppm=0.):
        """Use signed C_Q = e²qQ/h, with principal axes as columns."""
        q = hf.quadrupole(spin, cq_mhz, eta, axes=axes)
        return cls(spin, gamma_mhz_t, q, shielding_ppm=shielding_ppm)

    @classmethod
    def from_efg(cls, record, *, isotope=None, shielding_ppm=0.):
        """Use an efg_hfc.efg record and optional isotope with Z, I, g_N and Q.

        An explicit isotope replaces the mass-dependent spin, moment and
        gyromagnetic ratio together. Otherwise match the EFG mass number.
        """
        z = charge(record['symbol'])
        if isotope is None:
            mass, spin, q = record['isotope'], record['I'], record['Q']
            g = next((g for a, i, g in ISOTOPE_GYRO[z] if a == mass and i == spin), None)
            if g is None:
                raise ValueError('no matching gyromagnetic ratio, provide an explicit isotope')
        else:
            if z != isotope.Z:
                raise ValueError('isotope does not match the EFG element')
            spin, q, g = isotope.I, isotope.Q, isotope.g_N
        if q is None:
            raise ValueError('missing signed quadrupole moment in barn')
        tensor = hf.quadrupole_from_efg(spin, record['V'], q)
        return cls(spin, _scalar(g, 'g_N')*MU_N_MHZ_T, tensor, shielding_ppm=shielding_ppm)

    @classmethod
    def from_scf(cls, mf, atom, *, isotope=None, shielding=False):
        """One zero-based site, with optional orbital GIAO shielding."""
        from . import efg_hfc, nmr
        i = _integer(atom, 'atom', 0)
        if i >= mf.mol.natm:
            raise ValueError('atom index out of range')
        record = efg_hfc.efg(mf, atoms=[i])[0]
        sigma = nmr.shielding(mf, atoms=[i])['total'][0] if shielding else 0.
        return cls.from_efg(record, isotope=isotope, shielding_ppm=sigma)

    def hamiltonian(self, field_t=(0., 0., 0.)):
        """Cartesian static field in tesla, returning H/h in MHz."""
        return self._h-np.einsum('a,aij->ij', _vector(field_t, 'field_t'), self._moment)

    def _lines(self, fields, tensor, weights, temperature, backend):
        if backend == 'cpu':
            xp = np
        elif backend == 'gpu':
            import cupy as xp
        else:
            raise ValueError('backend must be cpu or gpu')
        upper, lower = np.tril_indices(len(self._h), -1)
        out = []
        size = max(1, 2**18//len(self._h)**2)
        for start in range(0, len(fields), size):
            sl = slice(start, start+size)
            h = self._h-np.einsum('na,aij->nij', fields[sl], self._moment)
            if xp is np:
                e, u = xp.linalg.eigh(h)
            else:
                import cupyx
                with cupyx.errstate(linalg='raise'):
                    e, u = xp.linalg.eigh(xp.asarray(h))
            op = u[:, None].conj().swapaxes(-1, -2) @ xp.asarray(self._moment) @ u[:, None]
            z = op[:, :, upper, lower]
            strength = xp.sum(z.conj()*(xp.asarray(tensor[sl]).swapaxes(-1, -2) @ z), axis=1).real
            if xp is not np:
                e, strength = xp.asnumpy(e), xp.asnumpy(strength)
            p, _, beta = _populations(e, temperature)
            gap = e[:, upper]-e[:, lower]
            strength *= weights[sl, None]
            thermal = p[:, lower]*(-np.expm1(-beta*gap))*strength
            out.append(np.stack([gap, strength, thermal], axis=0))
        gap, strength, thermal = np.concatenate(out, axis=1).reshape(3, -1)
        tol = 64*len(self._h)*_EPS*gap.max()
        keep = (gap > tol) & (strength > 0.)
        return _group(gap[keep], strength[keep], thermal[keep], tol)

    def lines(self, field_t=(0., 0., 0.), *, temperature_k, polarization=(1., 0., 0.)):
        """Single crystal with unit RF phasor e in Re[e exp(-2*pi*i*f*t)]."""
        b = _vector(field_t, 'field_t')
        e = _vector(polarization, 'polarization', unit=True, phasor=True)
        return self._lines(b[None], np.outer(e, e.conj())[None], np.ones(1), temperature_k, 'cpu')

    def powder(self, field_t=0., *, temperature_k, polarization=(1., 0., 0.), order=24,
               backend='cpu'):
        """Powder in a signed static field along laboratory z, with unit RF phasor.

        At zero field the rotational average is exact. Otherwise order
        controls a positive spherical product rule for the field direction.
        The remaining azimuth is integrated analytically.
        """
        b = _scalar(field_t, 'field_t')
        e = _vector(polarization, 'polarization', unit=True, phasor=True)
        if b == 0.:
            return self._lines(np.zeros((1, 3)), np.eye(3)[None]/3., np.ones(1),
                               temperature_k, backend)
        directions, weights = _directions(order)
        tensor = _powder_polarization(directions, e)
        return self._lines(b*directions, tensor, weights, temperature_k, backend)

    def nutation(self, frequency_mhz, rf_t, duration_us, *, temperature_k,
                 field_t=(0., 0., 0.), polarization=None, phase_rad=0., powder_order=None):
        """Selective resonant pulse in the interaction picture of the static Hamiltonian.

        rf_t is a vector of peak amplitudes at fixed duration. The drive
        is B1*cos(2*pi*f*t+phase) along the real coil axis. Use the same
        coil for detection. Acquisition is referenced to the carrier at
        the end of the pulse. Use powder_order for a zero-field powder.
        All equal-frequency transitions are driven coherently.
        """
        target = _scalar(frequency_mhz, 'frequency_mhz', positive=True)
        b = np.atleast_1d(_real(rf_t, 'rf_t'))
        if b.ndim != 1 or np.any(b < 0.):
            raise ValueError('use a nonnegative vector of RF amplitudes')
        duration = _scalar(duration_us, 'duration_us', nonnegative=True)
        phase = _scalar(phase_rad, 'phase_rad')
        field = _vector(field_t, 'field_t')
        if powder_order is None:
            axis = (1., 0., 0.) if polarization is None else polarization
            axes = _vector(axis, 'polarization', unit=True)[None]
            weights = np.ones(1)
        else:
            if np.any(field) or polarization is not None:
                raise ValueError('pulse powder average needs zero field and no explicit axis')
            axes, weights = _directions(powder_order)
        energy, u = np.linalg.eigh(self.hamiltonian(field))
        _, deviation, _ = _populations(energy, temperature_k)
        gaps = energy[:, None]-energy[None, :]
        tol = 128*len(u)*_EPS*max(gaps.max(), target)
        detuning = abs(gaps-target)
        mask = (detuning <= tol) & (gaps > 0.)
        if not mask.any():
            raise ValueError('choose an exact resonance frequency from lines or powder')
        # Discarded terms include DC spin operators and the counter-rotating part.
        nearest = float(detuning[~mask].min())
        moments = u.conj().T @ self._moment @ u
        amplitude = np.zeros(len(b), complex)
        drive_norm = np.linalg.norm(self._moment)
        batch = max(1, 2**17//len(u)**2)
        for start in range(0, len(axes), batch):
            sl = slice(start, start+batch)
            dipole = np.einsum('na,aij->nij', axes[sl], moments)*mask
            exciting = -.5*np.exp(-1j*phase)*dipole
            h1 = exciting+exciting.conj().swapaxes(1, 2)
            w, v = np.linalg.eigh(h1)
            back = v.conj().swapaxes(1, 2)
            rho = back @ (deviation[:, None]*v)
            z = back @ dipole @ v
            coeff = 2*rho*z.conj()*weights[sl, None, None]
            ray = (-2j*np.pi*duration*(w[:, :, None]-w[:, None, :])).ravel()
            step = max(1, 2**19//len(ray))
            for j in range(0, len(b), step):
                part = slice(j, j+step)
                # The initial density has no coherence at positive frequency.
                amplitude[part] += np.expm1(b[part, None]*ray) @ coeff.ravel()
        return Nutation(target, amplitude, nearest, float(.5*b.max()*drive_norm))
