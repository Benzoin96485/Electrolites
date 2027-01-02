"""Continuous-wave solid-effect DNP of an electron doublet and a few nuclei.

Static frequencies in cyclic MHz, fields in tesla, times in microseconds.
The thermal bath acts on the exactly mixed static states. Only the drive
is treated in the rotating-wave approximation. See docs/M3_ANISO_DNP.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.special import expit

from . import aniso, aniso_hyperfine_epr as hf
from .aniso_endor import MUB_MHZ_T, _axis, _scalar
from .aniso_nuclear_bath import _integer
from .aniso_radical_pair import Radical
from .aniso_zeem import _blocks

__all__ = ['Bath', 'Signal', 'SolidEffect', 'powder']


@dataclass(frozen=True)
class Bath:
    """Longitudinal and transverse times of an isolated spin half.

    For higher spins these parameters set spectral densities, not
    individual level lifetimes. See the definition in M3_ANISO_DNP.
    """
    t1_us: float
    t2_us: float

    def __post_init__(self):
        t1 = _scalar(self.t1_us, 'T1', positive=True)
        t2 = _scalar(self.t2_us, 'T2', positive=True)
        object.__setattr__(self, 't1_us', t1)
        object.__setattr__(self, 't2_us', t2)
        if t2 > 2*t1:
            raise ValueError('T2 must be at most 2*T1')


@dataclass(frozen=True)
class Signal:
    """Carrier-averaged spin fractions along the electronic and nuclear axes.

    First index is frequency or time. Nuclear columns follow the supplied
    site order. Thermal includes the electron (index 0) and then the nuclei.
    """
    electron: np.ndarray
    nuclear: np.ndarray
    thermal: np.ndarray

    @property
    def enhancement(self):
        """Signed nuclear on/off ratio, including the thermal baseline."""
        if np.min(abs(self.thermal[1:])) < 1.e-12:
            raise ValueError('nuclear thermal polarization too small to normalize')
        return self.nuclear/self.thermal[None, 1:]


def _dissipator(e, kt, spins, axes, baths, tol):
    """Row-major Davies generator in the static basis, in inverse us."""
    n = len(e)
    # Positive frequency is energy delivered to the bath by |i><j|.
    gaps = (e[None, :]-e[:, None]).ravel()
    order = np.argsort(abs(gaps))
    labels = np.empty(n*n, int)
    distinct = []
    for k, block in enumerate(_blocks(abs(gaps[order]), tol)):
        idx = order[block]
        labels[idx] = k*np.sign(gaps[idx])
        distinct.append(np.mean(abs(gaps[idx])))
    zero = labels == labels[0]
    jumps = []
    for s, axis, bath in zip(spins, axes, baths, strict=True):
        z = np.einsum('a,aij->ij', axis, s).ravel()
        # Sum over two mutually orthogonal transverse noise components
        # without choosing a particular basis of the perpendicular plane.
        transverse = s.reshape(3, -1)-axis[:, None]*z
        rate = 2./bath.t1_us*expit(gaps/kt)
        jumps.extend(transverse*np.sqrt(rate))
        pure = max(0., 1./bath.t2_us-.5/bath.t1_us)
        jumps.append(np.sqrt(2*pure)*z*zero)
    j = np.array(jumps)
    # J_ij J*_kl survives the secular average for equal Bohr frequencies.
    # Mask a Gram matrix to retain interference in each degenerate block.
    gram = j.T @ j.conj()
    gram[labels[:, None] != labels[None, :]] = 0.
    gram = gram.reshape(n, n, n, n)
    loss = np.einsum('ijil->lj', gram)
    recycling = gram.transpose(0, 2, 1, 3).reshape(n*n, n*n)
    d = recycling-.5*(np.kron(loss, np.eye(n))+np.kron(np.eye(n), loss.T))
    return d, float(np.min(np.diff(distinct)))


def _commutator(h):
    eye = np.eye(len(h))
    return -2j*np.pi*(np.kron(h, eye)-np.kron(eye, h.T))


class _Rotating:
    """Trace-constrained steady state and buildup for a common rotating frame."""

    def _prepare(self, f, b1_t):
        b1 = _scalar(b1_t, 'rotating field', nonnegative=True)
        e = self.energies_mhz
        if (np.any(f <= 0.) or np.any(np.maximum(self._max_gap-f, f-self.gap_mhz) > .25*f)
                or 2*b1*self._drive_norm > .1*f.min()):
            raise ValueError('microwave carrier or amplitude outside the rotating-wave regime')
        n = len(e)
        c = _commutator(b1*self.drive_mhz_t)
        # Solve directly for the change from the undriven state, eliminating the last
        # population by trace conservation. This avoids subtracting two
        # close-to-identity states in weak polarization measurements.
        rhs = -(c @ self._centered.ravel())[:-1]
        a = self.dissipator_us+c
        base = a[:-1, :-1].copy()
        base[:, ::n+1] -= a[:-1, -1:]
        return base, rhs

    def _matrices(self, base, f, xp):
        n = len(self.energies_mhz)
        e = xp.asarray(self.energies_mhz)[None, :]-xp.asarray(f)[:, None]*xp.asarray(self._orders)
        freq = (e[:, :, None]-e[:, None, :]).reshape(len(f), -1)[:, :-1]
        a = xp.broadcast_to(xp.asarray(base), (len(f), *base.shape)).copy()
        i = xp.arange(n*n-1)
        a[:, i, i] -= 2j*np.pi*freq
        return a

    def _read(self, deviations):
        n = len(self.energies_mhz)
        change = np.zeros((len(deviations), n*n), complex)
        change[:, :-1] = deviations
        change[:, -1] = -change[:, ::n+1].sum(axis=1)
        change = change.reshape(-1, n, n)
        if (not np.isfinite(change).all()
                or np.max(abs(change-change.conj().transpose(0, 2, 1))) > 1.e-7
                or np.linalg.eigvalsh(change+self._off_density).min() < -1.e-7):
            raise ArithmeticError('ill-conditioned driven density matrix')
        return self._reference+np.einsum('sij,tji->ts', self._obs, change).real

    def steady(self, microwave_mhz, b1_t, *, backend='cpu', batch_size=256):
        """Stationary solution at each frequency, returned in supplied order."""
        f = np.atleast_1d(aniso._real_grid(microwave_mhz))
        if f.ndim != 1:
            raise ValueError('supply a frequency or frequency vector')
        base, rhs = self._prepare(f, b1_t)
        block = _integer(batch_size, 'batch_size')
        if backend == 'gpu':
            import cupy as xp
            import cupyx
        elif backend == 'cpu':
            xp = np
        else:
            raise ValueError('choose cpu or gpu backend')
        values = np.empty((len(f), len(self._reference)))
        for start in range(0, len(f), block):
            sl = slice(start, start+block)
            a = self._matrices(base, f[sl], xp)
            b = xp.broadcast_to(xp.asarray(rhs)[:, None], (*a.shape[:2], 1)).copy()
            if backend == 'gpu':
                with cupyx.errstate(linalg='raise'):
                    dr = xp.asnumpy(xp.linalg.solve(a, b))
            else:
                dr = np.linalg.solve(a, b)
            values[sl] = self._read(dr[..., 0])
        return self._pack(values)

    def buildup(self, microwave_mhz, b1_t, times_us):
        """Switch on a single microwave tone at t=0 from the stationary undriven state."""
        f = np.array([_scalar(microwave_mhz, 'frequency', positive=True)])
        t = np.atleast_1d(aniso._real_grid(times_us))
        if t.ndim != 1 or np.any(t < 0.):
            raise ValueError('supply nonnegative irradiation times')
        base, rhs = self._prepare(f, b1_t)
        # Augment the affine equation by a constant to handle short delays
        # without subtracting nearly equal matrix exponentials.
        a = np.zeros((len(rhs)+1, len(rhs)+1), complex)
        a[:-1, :-1] = self._matrices(base, f, np)[0]
        a[:-1, -1] = -rhs
        dr = np.array([expm(x*a)[:-1, -1] for x in t])
        values = self._read(dr)
        return self._pack(values)


class SolidEffect(_Rotating):
    """Static electron-nuclear cluster with independent spin-lattice baths.

    Supply an aniso_radical_pair.Radical (e.g. from_kramers), a Cartesian
    field vector, and one Bath per spin. Polarization is along the positive
    electronic Zeeman axis g.T @ B or the applied field for each nucleus.
    B1 is the rotating component of a linearly polarized field 2 B1 cos.
    """

    def __init__(self, radical, field_t, temperature_k, electron_bath, nuclear_baths,
                 *, microwave_axis=(1., 0., 0.), max_states=12):
        if not isinstance(radical, Radical):
            raise TypeError('supply a Radical containing one electron doublet')
        sites = tuple(radical.nuclei)
        baths = (electron_bath, *nuclear_baths)
        if len(baths) != len(sites)+1 or not all(isinstance(x, Bath) for x in baths):
            raise ValueError('supply one Bath per spin')
        limit = _integer(max_states, 'max_states')
        if not sites or any(not _scalar(x.g_n, 'nuclear g factor') for x in sites):
            raise ValueError('supply at least one nucleus, each with a nonzero g factor')
        system = hf.from_tensors(.5, sites, g=radical.g, max_states=limit)
        b = aniso._field(aniso._real_grid(field_t))
        axes = [_axis(b @ hf._tensor(radical.g, 'g'))]+[_axis(b)]*len(sites)
        temp = _scalar(temperature_k, 'temperature', positive=True)
        kt = temp*aniso.KB_CM*hf.MHZ_PER_CM
        model = system.model
        h = np.diag(model.energies_cm)*hf.MHZ_PER_CM
        h = h+MUB_MHZ_T*np.einsum('a,aij->ij', b, model.moment)
        e, u = np.linalg.eigh(h)
        e -= e[0]
        n = len(e)
        k = n//2
        tol = 64*n*np.finfo(float).eps*max(1., e[-1])
        for block in _blocks(e, tol):
            e[block] = e[block].mean()
        self.energies_mhz = e
        self.gap_mhz = e[k]-e[k-1]
        self._max_gap = e[-1]
        self._orders = np.repeat([0, 1], k)
        s = u.conj().T @ model.spin @ u
        sz = np.einsum('a,aij->ij', axes[0], s)
        # Worst squared overlap of the entire low-energy band with
        # the lower bare electron subspace. Degenerate eigenvectors
        # need no individual labels.
        self.band_overlap = float(.5-np.linalg.eigvalsh(sz[:k, :k])[-1])
        if (self.gap_mhz <= max(tol, np.ptp(e[:k]), np.ptp(e[k:]))
                or self.band_overlap < .9):
            raise ValueError('need two well separated electronic bands')
        drive = MUB_MHZ_T*np.einsum('a,aij->ij', _axis(microwave_axis), system.electron)
        drive = u.conj().T @ drive @ u
        self._drive_norm = np.linalg.norm(drive, 2)
        drive[:k, :k] = drive[k:, k:] = 0.
        if np.linalg.norm(drive) < 1.e-12*self._drive_norm or not self._drive_norm:
            raise ValueError('microwave has no electronic transition strength')
        self.drive_mhz_t = drive

        spins = [s]
        for site, zi in zip(sites, system.nuclear, strict=True):
            spins.append(u.conj().T @ zi @ u/(-site.g_n*hf.MU_N_OVER_MU_B))
        self.dissipator_us, self.min_bohr_spacing_mhz = _dissipator(
            e, kt, spins, axes, baths, tol)
        obs = np.einsum('sa,saij->sij', axes, spins)
        obs /= np.array([.5]+[x.spin for x in sites])[:, None, None]
        # Cycle averaging removes interband coherences of the detector.
        obs[:, :k, k:] = obs[:, k:, :k] = 0.
        self._obs = obs
        w = np.expm1(-e/kt)
        den = np.exp(-e/kt).sum()
        self._centered = np.diag((w-w.mean())/den)
        self.populations = np.exp(-e/kt)/den
        self._off_density = np.diag(self.populations)
        error = self.dissipator_us @ np.diag(self.populations).ravel()
        if np.max(abs(error)) > 1.e-11*np.max(abs(self.dissipator_us)):
            raise ArithmeticError('static bath failed the thermal stationarity check')
        self.thermal = np.einsum('sii,i->s', obs, self._centered.diagonal()).real

        self._reference = self.thermal

    def _pack(self, values):
        return Signal(values[:, 0], values[:, 1:], self.thermal.copy())


def powder(radical, field_t, temperature_k, electron_bath, nuclear_baths,
           microwave_mhz, b1_t, *, order, max_states=12, backend='cpu', batch_size=256):
    """SO(3) average for a perpendicular, linearly polarized microwave.

    The polar Gauss order n gives 2*n azimuths and n rotations of the
    polarization in a half turn. Average spin fractions before dividing.
    Check convergence in n for each frequency resolution.
    """
    b = _scalar(field_t, 'field magnitude', positive=True)
    n = _integer(order, 'order', 2)
    baths = tuple(nuclear_baths)
    z, w = np.polynomial.legendre.leggauss(n)
    total = 0.
    for c, weight in zip(z, w, strict=True):
        s = np.sqrt(1-c*c)
        for phi in np.arange(2*n)*np.pi/n:
            x, y = np.cos(phi), np.sin(phi)
            axis = np.array([s*x, s*y, c])
            u, v = np.array([c*x, c*y, -s]), np.array([-y, x, 0.])
            for phase in np.arange(n)*np.pi/n:
                mw = u*np.cos(phase)+v*np.sin(phase)
                model = SolidEffect(radical, b*axis, temperature_k, electron_bath, baths,
                                    microwave_axis=mw, max_states=max_states)
                result = model.steady(microwave_mhz, b1_t, backend=backend, batch_size=batch_size)
                total += weight*np.vstack([result.thermal, np.c_[result.electron, result.nuclear]])
    total /= 4*n*n
    return Signal(total[1:, 0], total[1:, 1:], total[0])
