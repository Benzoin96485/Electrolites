"""Magnetic inelastic neutron scattering from a finite spin-orbit manifold.

Use Q = k_in - k_out in inverse angstrom and positive transfer for neutron
energy loss. Moments are in mu_B, positions in bohr. Only magnetic dipole
scattering is included. See docs/M3_ANISO_INS.md.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.data import nist
from scipy.constants import c, e, h, hbar, m_n
from scipy.special import ndtr, spherical_jn

from . import aniso, aniso_local
from .aniso_zeem import _blocks

MEV_PER_CM = h*c*1.e5/e
NEUTRON_MEV_A2 = hbar**2*1.e23/(2*m_n*e)
BARN_PER_MU_B2 = 2.695**2/100


def _real(v, name):
    a = np.asarray(v)
    if not a.size or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite and real')
    return a.astype(float, copy=False)


def _scalar(x, name, *, zero=False):
    a = _real(x, name)
    if a.ndim or (a < 0. if zero else a <= 0.):
        raise ValueError(f'invalid {name}')
    return float(a)


def _magnitudes(q):
    q = np.atleast_1d(_real(q, 'Q'))
    if q.ndim != 1 or np.any(q < 0.):
        raise ValueError('give nonnegative wave number magnitudes')
    return q


def form_factor(q, coefficients):
    """Radial Gaussian form factors at |Q| in inverse angstrom.

    Supply rows (A,a,B,b,C,c,D) for A exp(-a s^2) + ... + D, s=Q/(4 pi).
    The result has axes (wave number, site).
    """
    q = _magnitudes(q)
    v = np.atleast_2d(_real(coefficients, 'form-factor parameters'))
    if v.ndim != 2 or v.shape[1] != 7:
        raise ValueError('give seven coefficients per site')
    s2 = (q[:, None, None]/(4*np.pi))**2
    return (np.exp(-s2*v[:, 1::2])*v[:, :6:2]).sum(axis=-1)+v[:, -1]


def _factors(factors, q, sites):
    if callable(factors):
        factors = factors(q)
    f = _real(factors, 'form factors')
    if f.shape not in ((), (sites,), (len(q), 1), (len(q), sites)):
        raise ValueError('form factors must be scalar, per site, or (wave number, site)')
    return np.broadcast_to(f, (len(q), sites))


@dataclass(frozen=True)
class Lines:
    """Thermally weighted magnetic transitions, axes (Q, transition).

    initial and final index energy multiplets. populations sum over each
    multiplet. The sum over all initial and final sublevels is already
    included in each intensity. The spin-flip names give incident first.
    """
    q_inv_angstrom: np.ndarray
    levels_cm: np.ndarray
    sizes: np.ndarray
    populations: np.ndarray
    initial: np.ndarray
    final: np.ndarray
    intensity_mu_b2: np.ndarray
    nonflip_mu_b2: np.ndarray | None = None
    plus_minus_mu_b2: np.ndarray | None = None
    minus_plus_mu_b2: np.ndarray | None = None

    @property
    def transfer_mev(self):
        """Positive for energy lost by a neutron."""
        return (self.levels_cm[self.final]-self.levels_cm[self.initial])*MEV_PER_CM

    def _weights(self, channel):
        channels = {'unpolarized': self.intensity_mu_b2, 'nonflip': self.nonflip_mu_b2,
                    'plus_minus': self.plus_minus_mu_b2, 'minus_plus': self.minus_plus_mu_b2}
        if channel not in channels or channels[channel] is None:
            raise ValueError('unknown channel or missing single-crystal polarization')
        return channels[channel]

    def cross_section(self, incident_mev, *, channel='unpolarized'):
        """Integrated magnetic line weights in barn/sr per scatterer.

        Apply k_out/k_in and reject kinematically inaccessible (|Q|, energy)
        pairs. For a crystal the incident direction must also be realizable.
        """
        incident = _scalar(incident_mev, 'incident energy')
        ki = np.sqrt(incident/NEUTRON_MEV_A2)
        kf = np.sqrt(np.maximum(incident-self.transfer_mev, 0.)/NEUTRON_MEV_A2)
        q = self.q_inv_angstrom[:, None]
        tol = 16*np.finfo(float).eps*(ki+kf)
        ok = (abs(ki-kf) <= q+tol) & (q <= ki+kf+tol)
        return self._weights(channel)*(BARN_PER_MU_B2*kf/ki)*ok

    def bins(self, edges_mev, *, fwhm_mev=0., incident_mev=None, channel='unpolarized'):
        """Integrate sticks or unit-area Gaussian lines over energy bins.

        Returns mu_B^2 per bin, or barn/sr per bin when incident_mev is
        supplied. Instrument smearing acts after the kinematic selection.
        """
        edges = _real(edges_mev, 'bin edges')
        if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0.):
            raise ValueError('give strictly increasing energy bin edges in meV')
        width = _scalar(fwhm_mev, 'energy width', zero=True)
        weights = (self._weights(channel) if incident_mev is None else
                   self.cross_section(incident_mev, channel=channel))
        energy = self.transfer_mev
        if width == 0.:
            # Sum into each bin independently. Differencing a cumulative
            # histogram can erase a weak line after a strong elastic peak.
            idx = np.searchsorted(edges, energy, side='right')-1
            idx[energy == edges[-1]] -= 1
            ok = (idx >= 0) & (idx < len(edges)-1)
            out = np.zeros((len(weights), len(edges)-1))
            for dst, row in zip(out, weights, strict=True):
                np.add.at(dst, idx[ok], row[ok])
            return out
        out = np.zeros((len(weights), len(edges)-1))
        scale = np.sqrt(8*np.log(2))/width
        block = max(1, 524288//len(edges))
        for j in range(0, len(energy), block):
            sl = slice(j, j+block)
            x = (edges[None, :]-energy[sl, None])*scale
            # Evaluate tails on the side where the CDF is small.
            left, right = x[:, :-1], x[:, 1:]
            flip = left > 0.
            mass = ndtr(np.where(flip, -left, right))-ndtr(np.where(flip, -right, left))
            out += weights[:, sl] @ mass
        return out


def _spin_axes(polarization):
    p = _real(polarization, 'polarization')
    if p.shape != (3,) or not np.any(p):
        raise ValueError('give a nonzero polarization axis')
    p = p/np.hypot.reduce(p)
    x = np.cross(p, np.eye(3)[np.argmin(abs(p))])
    x /= np.linalg.norm(x)
    y = np.cross(p, x)
    return np.stack((p, x+1j*y, x-1j*y))


def _j0m1(z):
    """Regular at the origin, including forbidden forward transitions."""
    y = z*z
    series = y*(-1/6+y*(1/120+y*(-1/5040+y/362880)))
    return np.where(z < .05, series, spherical_jn(0, z)-1.)


class Scattering:
    """Local magnetic operators in the eigenbasis of the coupled states.

    Input moments have axes (site, xyz, final, initial) and include their
    physical sign. positions_bohr has one Cartesian vector per magnetic
    site. Use from_centers to build this basis with the Lines Hamiltonian.
    """

    def __init__(self, energies_cm, moment_mu_b, positions_bohr, *, field=(0., 0., 0.),
                 degeneracy_cm=1.e-8):
        energy = _real(energies_cm, 'energies')
        if energy.ndim != 1 or np.any(np.diff(energy) < 0):
            raise ValueError('give ascending energies in cm^-1')
        mu = np.asarray(moment_mu_b)
        if mu.ndim != 4 or not len(mu):
            raise ValueError('give one vector operator per magnetic site')
        pos = _real(positions_bohr, 'positions')
        if pos.shape != (len(mu), 3):
            raise ValueError('give one position per magnetic site in bohr')
        self.moment_mu_b = np.stack([aniso._vector(v, len(energy), 'site moment') for v in mu])
        self.positions_bohr = pos.copy()
        self.field = aniso._field(_real(field, 'field'))
        energy = energy-energy[0]
        self.energies_cm = energy
        tol = max(_scalar(degeneracy_cm, 'degeneracy tolerance', zero=True),
                  32*np.finfo(float).eps*max(1., energy[-1]))
        starts = np.array([b.start for b in _blocks(energy, tol)])
        self._starts = starts
        self.sizes = np.diff(np.r_[starts, len(energy)])
        self.levels_cm = np.add.reduceat(energy, starts)/self.sizes

    @classmethod
    def from_centers(cls, centers, exchange=(), *, dipolar=False, field=(0., 0., 0.),
                     degeneracy_cm=1.e-8, max_states=512):
        """Diagonalize the retained product basis, using H_ex = -S_i.J.S_j."""
        if (not isinstance(max_states, (int, np.integer)) or isinstance(max_states, bool)
                or max_states < 1):
            raise ValueError('max_states must be a positive integer')
        centers = tuple(centers)
        positions = [aniso._position(c.position) for c in centers]
        field = aniso._field(_real(field, 'field'))
        cluster = aniso_local.Cluster(centers, exchange, dipolar=dipolar, excited=False,
                                     max_states=max_states)
        _, energy, u = cluster._solve(field)
        moments = [aniso_local._transform(aniso_local._single_site(u, i, cluster.dims), -m.moment)
                   for i, m in enumerate(cluster._models)]
        return cls(energy, moments, positions, field=field, degeneracy_cm=degeneracy_cm)

    @classmethod
    def from_model(cls, model, *, field=(0., 0., 0.), degeneracy_cm=1.e-8):
        """Single-site dipole approximation to a single SOC manifold."""
        if not isinstance(model, aniso.SpinOrbitModel) or len(model.parts) != 1:
            raise ValueError('give one SOC manifold without thermodynamic corrections')
        field = aniso._field(_real(field, 'field'))
        h = np.diag(model.energies_cm)+aniso.MUB_CM*np.einsum('a,aij->ij', field, model.moment)
        energy, u = np.linalg.eigh(h)
        return cls(energy, [-u.conj().T @ model.moment @ u], [[0., 0., 0.]],
                   field=field, degeneracy_cm=degeneracy_cm)

    @classmethod
    def from_effective(cls, reduction, positions_bohr, *, degeneracy_cm=1.e-8):
        """Use consistently downfolded local moments at the reduction field."""
        from .aniso_virtual import EffectiveCluster

        if not isinstance(reduction, EffectiveCluster):
            raise TypeError('give a virtual-excitation reduction')
        energy, u = np.linalg.eigh(reduction.hamiltonian_cm)
        m = u.conj().T @ reduction.moment_mu_b @ u
        return cls(energy, m, positions_bohr, field=reduction.field_t,
                   degeneracy_cm=degeneracy_cm)

    def _lines(self, q, temperature, elastic, blocks):
        t = _scalar(temperature, 'temperature', zero=True)
        if not isinstance(elastic, (bool, np.bool_)):
            raise ValueError('elastic must be boolean')
        energy = self.levels_cm-self.levels_cm[0]
        p = np.exp(-energy/(aniso.KB_CM*t)) if t else (energy == 0.).astype(float)
        p /= p @ self.sizes
        final, initial = np.indices((len(p), len(p))).reshape(2, -1)
        if not elastic:
            keep = final != initial
            final, initial = final[keep], initial[keep]
        order = np.argsort(energy[final]-energy[initial], kind='stable')
        final, initial = final[order], initial[order]
        result = None
        for sl, matrices in blocks:
            if result is None:
                result = [np.empty((len(q), len(initial))) for _ in matrices]
            for dest, values in zip(result, matrices, strict=True):
                summed = np.add.reduceat(values, self._starts, axis=1)
                summed = np.add.reduceat(summed, self._starts, axis=2)
                dest[sl] = summed[:, final, initial]*p[initial]
        return Lines(q, self.levels_cm, self.sizes, p*self.sizes, initial, final, *result)

    def _batches(self, q):
        size = max(1, 262144//len(self.energies_cm)**2)
        for start in range(0, len(q), size):
            yield slice(start, start+size)

    def crystal(self, q_vectors, temperature, *, factors=1., polarization=None, elastic=False):
        """Single-crystal lines at one or more nonzero Q vectors in A^-1.

        polarization is an optional common spin quantization axis for
        ideal incident and analyzed neutrons. Include the entire degenerate
        zero-frequency block with elastic=True.
        """
        vectors = np.atleast_2d(_real(q_vectors, 'momentum transfer'))
        if vectors.ndim != 2 or vectors.shape[1] != 3 or np.any(~np.any(vectors, axis=1)):
            raise ValueError('give nonzero Cartesian Q vectors')
        q = np.hypot.reduce(vectors, axis=1)
        n = vectors/q[:, None]
        factors = _factors(factors, q, len(self.moment_mu_b))
        pos = (self.positions_bohr-self.positions_bohr[0])*nist.BOHR
        op = self.moment_mu_b.reshape(len(pos), -1)
        axes = None if polarization is None else _spin_axes(polarization)

        def blocks():
            for sl in self._batches(q):
                phase = np.exp(1j*(vectors[sl] @ pos.T))*factors[sl]
                amp = (phase @ op).reshape(-1, *self.moment_mu_b.shape[1:])
                unit = n[sl, :, None, None]
                amp -= unit*(unit*amp).sum(axis=1, keepdims=True)
                values = [(abs(amp)**2).sum(axis=1)]
                if axes is not None:
                    values.extend(abs(np.einsum('ka,qaij->kqij', axes, amp))**2)
                yield sl, values

        return self._lines(q, temperature, elastic, blocks())

    def powder(self, q, temperature, *, factors=1., elastic=False):
        """Exact zero-field unpolarized powder average, q in inverse angstrom.

        Use single-crystal integration over oriented fields for a powder
        in an external field. Site form factors must depend only on |Q|.
        """
        if np.any(self.field):
            raise ValueError('analytic powder average requires zero field')
        q = _magnitudes(q)
        mu = self.moment_mu_b
        factors = _factors(factors, q, len(mu))
        pos = self.positions_bohr

        def blocks():
            for sl in self._batches(q):
                amp = (factors[sl] @ mu.reshape(len(mu), -1)).reshape(-1, *mu.shape[1:])
                # Evaluate the uniform term as a coherent square. Add
                # only the Q-dependent changes of off-site correlations.
                values = 2/3*(abs(amp)**2).sum(axis=1)
                for i in range(len(mu)):
                    for j in range(i):
                        r = pos[i]-pos[j]
                        length = np.linalg.norm(r)
                        if not length:
                            continue
                        axis = r/length
                        z = q[sl]*(length*nist.BOHR)
                        f = 2*factors[sl, i]*factors[sl, j]
                        a = (mu[i]*mu[j].conj()).sum(axis=0).real
                        along = np.einsum('a,saij->sij', axis, mu[[i, j]])
                        b = (along[0]*along[1].conj()).real-a/3
                        values += (2/3*f*_j0m1(z))[:, None, None]*a
                        values += (f*spherical_jn(2, z))[:, None, None]*b
                yield sl, [np.maximum(values, 0.)]

        return self._lines(q, temperature, elastic, blocks())
