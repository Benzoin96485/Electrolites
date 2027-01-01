"""Electric Rayleigh and electronic Raman scattering with singlet EE-ADC(2).

See docs/M3_ADC_LIGHT_SCATTERING.md for both Kramers-Heisenberg terms,
the rotating-wave limit and the photon cross-section convention.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from . import adc_cvs_resolvent as cvs, adc_hyperpolarizability as hp
from . import adc_polarizability as ap, adc_rixs, adc_two_photon as tpa, rocis_rixs
from ._population import array_module, host

__all__ = ['analyze', 'rayleigh', 'Response']


@dataclass
class Response:
    """Host arrays for Rayleigh (label -1) followed by the selected final roots.

    Amplitudes have axes [incident, final, outgoing, incoming] in atomic
    units. The Cartesian dipoles include the electron charge sign. The first
    row of dipole is the total permanent dipole. positive and negative use
    the subtracted ISR operator. forward and reverse include the complete
    permanent-dipole contributions in each time ordering.
    """
    incident_ev: np.ndarray
    gamma_ev: float
    final_ev: np.ndarray
    final: np.ndarray
    final_groups: tuple
    dipole: np.ndarray
    positive: np.ndarray
    negative: np.ndarray | None
    residual: np.ndarray
    final_residual: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def rotating_wave(self):
        return self.negative is None

    @property
    def emission_ev(self):
        """Signed energy left for the emitted photon. Closed channels have zero weight."""
        return self.incident_ev[:, None]-self.final_ev

    @property
    def permanent(self):
        """Reference terms of the absorption-first amplitude, zero in closed channels."""
        z = (self.incident_ev+.5j*self.gamma_ev)/HARTREE2EV
        y = (self.emission_ev+.5j*self.gamma_ev)/HARTREE2EV
        opened = y.real > 0.
        # For f=0 the two terms refer to the same intermediate ground
        # state, so include it once only. Never form 1/0 at threshold.
        inv = np.divide(1., y, where=opened, out=np.zeros_like(y))
        inv[:, 0] = 0.
        product = self.dipole[:, :, None]*self.dipole[0, None, :]
        return (-(opened/z[:, None])[:, :, None, None]*product
                - inv[:, :, None, None]*product.swapaxes(1, 2))

    @property
    def forward(self):
        return self.positive+self.permanent

    @property
    def reverse(self):
        return None if self.rotating_wave else self.negative-self.permanent

    @property
    def tensor(self):
        """Sum both paths after analytic cancellation, or only the forward path."""
        return self.forward if self.rotating_wave else self.positive+self.negative

    def _elastic(self, elastic):
        if elastic is None:
            return len(self.final) == 1
        if not isinstance(elastic, (bool, np.bool_)):
            raise ValueError('elastic must be a boolean')
        if not elastic and len(self.final) == 1:
            raise ValueError('select valence states or request elastic scattering')
        return bool(elastic)

    def lines(self, *, elastic=None, polarization=None, orientational_average=False,
              angle_deg=None, device='auto'):
        """Photon cross sections at each line center before lifetime broadening.

        Default integration is over observation directions, polarizations
        and random molecular orientations. Supply a pair of incident and
        outgoing polarization vectors, or angle_deg between the incident
        linear polarization and emitted wavevector for a powder detector.
        By default only rayleigh() includes the elastic channel.
        """
        elastic = self._elastic(elastic)
        pol, angle_deg = adc_rixs._analyzer(
            dict(pol=rocis_rixs._polarization(polarization)), orientational_average, angle_deg)
        backend, xp = rocis_rixs._module(device, self.backend)
        k = int(not elastic)
        strength = host(cvs._intensity(xp.asarray(self.tensor[:, k:]), xp, pol,
                                       angle_deg, orientational_average))
        x = self.incident_ev[:, None]
        y = self.emission_ev[:, k:]
        factor = (ALPHA/HARTREE2EV)**4*x*np.maximum(y, 0.)**3
        integrated = pol is None and angle_deg is None
        if integrated:
            factor *= 8.*np.pi/9.
        cross = strength*factor
        if not np.isfinite(cross).all():
            raise FloatingPointError('nonfinite photon cross section')
        starts = np.cumsum([0]+list(map(len, self.final_groups[k:-1])))
        return dict(backend=backend, incident_ev=self.incident_ev, emission_ev=y,
                    final=self.final[k:], final_ev=self.final_ev[k:],
                    final_groups=self.final_groups[k:], elastic=bool(elastic),
                    polarization=pol, angle_deg=angle_deg,
                    orientational_average=orientational_average or pol is None,
                    strength=strength, cross_section=cross,
                    grouped=np.add.reduceat(cross, starts, axis=1),
                    units='a0^2' if integrated else 'a0^2/sr')

    def spectrum(self, loss_ev=None, *, emission_ev=None, fwhm_ev, elastic=None,
                 polarization=None, orientational_average=False, angle_deg=None,
                 block_size=32, device='auto'):
        """Broaden final levels on one grid with the adc_rixs photon phase space."""
        elastic = self._elastic(elastic)
        data = cvs.Response(self.incident_ev, self.gamma_ev, self.tensor, self.final_ev,
                            self.final, self.final_groups, self.residual, self.backend,
                            self.metadata)
        return data.spectrum(loss_ev, emission_ev=emission_ev, fwhm_ev=fwhm_ev, elastic=elastic,
                             polarization=polarization, orientational_average=orientational_average,
                             angle_deg=angle_deg, block_size=block_size, device=device)


def _dipoles(system, vectors):
    """Recover signed ground transitions from the complete physical spatial metric."""
    xp = array_module(system.a)
    _, ground = hp._operators(system)
    if vectors is None:
        return ground[None]
    n = len(system.singles)
    d = system.doubles
    metric = d-.5*d.swapaxes(2, 3)
    u = xp.asarray(vectors)
    transition = u[:, :n] @ system.singles+u[:, n:] @ metric.reshape(-1, 3)
    return np.vstack((ground, -host(transition)))


def _paths(system, vectors, x, levels, gamma, rotating_wave):
    """Deduplicate shifts and project only onto reachable final states."""
    y = x[:, None]-levels
    i, j = np.nonzero(y > 0.)
    z = (x[i]+.5j*gamma)/HARTREE2EV
    legs = 1 if rotating_wave else 2
    if not rotating_wave:
        # The real electronic Hamiltonian gives R(-w'-i gamma) by
        # conjugating R(-w'+i gamma). The crossed indices also reverse.
        z = np.r_[z, (-y[i, j]+.5j*gamma)/HARTREE2EV]
    shifts, inverse = np.unique(z, return_inverse=True)
    system.check(shifts)
    order = np.argsort(inverse)
    starts = np.searchsorted(inverse[order], np.arange(len(shifts)+1))

    def positions(k):
        return order[starts[k]:starts[k+1]]

    def select(k):
        finals = j[positions(k) % len(i)]
        return np.unique(finals[finals > 0])-1

    shape = (len(x), len(levels))
    out = np.zeros((legs,)+shape+(3, 3), complex)
    errors = np.zeros(shape+(legs,))
    for k, elastic, residual, rows in tpa._project(system, vectors, shifts, select):
        rows = {key+1: host(value) for key, value in rows.items()}
        rows[0] = elastic.T
        for item in positions(k):
            leg, pair = divmod(item, len(i))
            a, b = i[pair], j[pair]
            matrix = rows[b]
            out[leg, a, b] = matrix.conj() if leg else matrix.T
            errors[a, b, leg] = residual
    if not np.isfinite(out).all():
        raise ArithmeticError('nonfinite ADC scattering amplitude')
    return out[0], None if rotating_wave else out[1], errors, len(shifts)


def _grid(incident_ev, gamma_ev, rotating_wave, origin):
    if (isinstance(gamma_ev, bool) or not isinstance(gamma_ev, Real)
            or not np.isfinite(gamma_ev) or gamma_ev < 0.):
        raise ValueError('gamma_ev must be a nonnegative finite FWHM in eV')
    if not isinstance(rotating_wave, (bool, np.bool_)):
        raise TypeError('rotating_wave must be boolean')
    if origin is not None and not isinstance(origin, str):
        a = host(origin)
        if a.shape != (3,) or a.dtype.kind not in 'iuf':
            raise ValueError('supply a real origin vector in bohr')
    return rocis_rixs._grid(np.atleast_1d(host(incident_ev)), 'incident', True)


def _evaluate(system, vectors, x, levels, groups, gamma_ev, rotating_wave, final, **metadata):
    dipole = _dipoles(system, vectors)
    forward, reverse, residual, n = _paths(system, vectors, x, levels, gamma_ev, rotating_wave)
    labels = np.concatenate(groups)
    info = dict(system.info, shifts=n, **metadata)
    result = Response(x, float(gamma_ev), levels, labels, groups, dipole,
                      forward, reverse, residual, final, info)
    if not np.isfinite(dipole).all() or not np.isfinite(result.tensor).all():
        raise ArithmeticError('nonfinite ADC scattering dipole or amplitude')
    return result


def rayleigh(mf, incident_ev, *, gamma_ev, rotating_wave=False, frozen=None, auxbasis=None,
             gpu=False, origin='charge', block_size=16, batch_size=8, max_memory=None):
    """Elastic scattering directly from a closed-shell RHF reference.

    No excited-state eigenvectors are needed. Photon energies and the
    intermediate FWHM are in eV, the origin in bohr. The single final
    channel is included by default in lines and spectrum.
    """
    x = _grid(incident_ev, gamma_ev, rotating_wave, origin)
    bound = len(x)*(1 if rotating_wave else 2)
    system = ap._system(mf, bound, frozen=frozen, auxbasis=auxbasis, gpu=gpu,
                        origin=origin, block_size=block_size, batch_size=batch_size,
                        max_memory=max_memory)
    return _evaluate(system, None, x, np.zeros(1), ((-1,),), gamma_ev, rotating_wave,
                     np.empty(0))


def analyze(adc, incident_ev, indices=None, *, gamma_ev, rotating_wave=False,
            origin='charge', degeneracy_tol=1.e-8, block_size=16, batch_size=4,
            max_memory=None):
    """Coherent Kramers-Heisenberg amplitudes in the full active singlet space.

    Use valence RHF singlets from adc_ee.solve. indices selects complete
    zero-based final groups. The ground state is always included separately.
    Give one or more positive incident energies and a common intermediate
    FWHM gamma_ev, both in eV. Zero width is allowed away from poles.
    rotating_wave=True keeps absorption first and omits emission first.
    The reference terms then remain in the amplitude. Choose a common
    origin in bohr when comparing ionic rotating-wave calculations.
    """
    x = _grid(incident_ev, gamma_ev, rotating_wave, origin)
    data, energy, tol = tpa._states(adc, indices, degeneracy_tol)
    groups = ((-1,),)+data.groups
    centers = [np.mean(data.es.E[list(g)]) for g in data.groups]
    levels = HARTREE2EV*np.repeat([0.]+centers, list(map(len, groups)))
    # Size the output allowance before allocating the scattering schedule.
    bound = len(x)*len(levels)*(1 if rotating_wave else 2)
    system, vectors, final, report = tpa._system(
        adc, data, energy, tol, bound, origin, block_size, batch_size, max_memory)
    return _evaluate(system, vectors, x, levels, groups, gamma_ev, rotating_wave,
                     final, rank_check=report, degeneracy_tol=tol)
