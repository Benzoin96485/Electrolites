"""Zeeman operators and magnetic properties on spin-projected TDA states.

Use soc_response.projected_multiplets(..., magnetic=True) or
space.project(..., magnetic=True). See docs/M3_SOC_PROJECTED_MAGNETISM.md.
"""
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import _soc_multiplets as sm
from . import qdpt
from ._population import array_module, host
from ._soc_projection import ProjectedMultiplets, _checked, _join

_MU = nist.BOHR_MAGNETON / nist.HARTREE2J  # Eh / T
_KB = nist.BOLTZMANN / nist.HARTREE2J
_CGS = .1 * nist.AVOGADRO * nist.BOHR_MAGNETON  # mu_B/T to cm^3/mol
_POWDER_BYTES = 64 << 20


class _Angular:
    """Project two spatial vector operators alongside the dipole in one quadrature."""

    def __init__(self, space, nr):
        mol, (ca, cb) = space._mol, space._coeff
        xp = array_module(ca)
        self.origin = np.average(mol.atom_coords(), weights=mol.atom_charges(), axis=0)
        # L = -i (r-O) x grad. ipovlp differentiates the bra, hence
        # <p> = +i <grad bra|ket>. Store real coefficients of i.
        with mol.with_common_orig(self.origin):
            ang = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
        mom = mol.intor('int1e_ipovlp', comp=3, hermi=2)
        ao = xp.asarray(np.concatenate((-ang, mom)))
        self.op = _join(sm._operator(ca.T @ ao @ ca, cb.T @ ao @ cb, None, mol.nelec), xp)
        self.raw = xp.zeros((6, nr, nr))

    def accumulate(self, rot, factor):
        for k, op in enumerate(self.op):
            self.raw[k] += factor*rot.one(op)

    def attach(self, result):
        op = _checked(host(self.raw), -1, 'orbital and linear momentum')
        b = result.transform
        top = b.T @ op @ b
        # Both spatial operators are spin scalars.
        _, s, m = np.array(result.labels).T
        root = np.cumsum(s == m)-1
        same = (s[:, None] == s) & (m[:, None] == m)
        full = 1j*top[:, root[:, None], root]*same
        spin = np.zeros_like(full[:3])
        for i in np.flatnonzero(s == m):
            sl = slice(i, i+int(2*s[i]+1))
            spin[:, sl, sl] = qdpt._spin(s[i])
        return MagneticMultiplets(**vars(result), origin=self.origin, spin=spin,
                                  orbital=full[:3], momentum=full[3:])


@dataclass
class FieldScan:
    """Host arrays. Axes are (temperature, field, ...) except levels (field, state)."""

    temperature: np.ndarray
    field: np.ndarray
    levels_eh: np.ndarray
    populations: np.ndarray
    free_energy_eh: np.ndarray
    moment_mu_b: np.ndarray
    susceptibility_cm3_mol: np.ndarray
    device: str

    @property
    def isotropic_cm3_mol(self):
        return np.trace(self.susceptibility_cm3_mol, axis1=-2, axis2=-1)/3.


@dataclass
class PowderResponse:
    """Uniform orientation average. Field and response are longitudinal."""

    temperature: np.ndarray
    field: np.ndarray
    moment_mu_b: np.ndarray
    susceptibility_cm3_mol: np.ndarray
    order: int
    device: str


@dataclass
class SpinHamiltonian:
    """Canonical projection of an isolated group onto a spin-free parent.

    g[alpha, beta] multiplies B_alpha S_beta in units of mu_B. Columns of
    g_axes are the laboratory axes for the nonnegative principal values.
    The fitted Zeeman and SOC-only ZFS operators use the same parent basis.
    """

    parent: int
    first: int
    spin: float
    weights: np.ndarray
    isolation_eh: float
    zeeman: np.ndarray
    g: np.ndarray
    principal_g: np.ndarray
    g_axes: np.ndarray
    g_residual: float
    zfs: qdpt.ZeroFieldSplitting | None

    @property
    def min_weight(self):
        return float(self.weights.min())


def _real(x, ndim, name):
    a = host(x)
    if a.ndim != ndim or not a.size or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite real array of dimension {ndim}')
    return a.astype(float, copy=False)


def _xyz(x, name):
    x = _real(x, 1, name)
    if x.shape != (3,):
        raise ValueError(f'{name} requires three Cartesian components')
    return x


def _temperature(x):
    t = _real(x, 1, 'temperature')
    if (t <= 0.).any() or (_KB*t < np.finfo(float).tiny).any():
        raise ValueError('give positive temperatures in K')
    return t


def _principal(m):
    """SVD of the real Zeeman coefficients in the effective spin basis."""
    axes, g, _ = np.linalg.svd(m)
    axes = axes[:, ::-1].copy()
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return g[::-1].copy(), axes


def _coefficients(z, spin):
    norm = np.trace(spin[2] @ spin[2]).real
    return np.einsum('aij,bji->ab', z, spin).real/norm


def _window(e, first, size, tol):
    sm._positive(tol, 'tol')
    if (isinstance(first, bool) or not isinstance(first, Integral)
            or not 0 <= first <= len(e)-size):
        raise ValueError('first must select a complete group of mixed levels')
    end = first+size
    gap = min(e[first]-e[first-1] if first else np.inf,
              e[end]-e[end-1] if end < len(e) else np.inf)
    if gap <= tol:
        raise ValueError('select an isolated group without splitting a degeneracy')
    return slice(first, end), float(gap)


def _backend(device, backend):
    if device == 'auto':
        device = backend
    if device == 'gpu':
        import cupy
        return cupy
    if device != 'cpu':
        raise ValueError("device must be 'auto', 'cpu' or 'gpu'")
    return np


def _response(xp, levels, z, kt):
    """Exact Boltzmann derivative for a block of temperatures and fields."""
    exp = xp.exp(-(levels-levels[:, :1])[None]/kt[:, None, None])
    partition = exp.sum(axis=-1)
    free = levels[:, 0]-kt[:, None]*xp.log(partition)
    p = exp/partition[:, :, None]
    mean = (z.diagonal(axis1=-2, axis2=-1).real*p[:, :, None, :]).sum(axis=-1)
    # Center before squaring, including for a nearly polarized ensemble.
    centered = z[None]-mean[..., None, None]*xp.eye(z.shape[-1])
    gap = xp.abs(levels[:, :, None]-levels[:, None, :])[None]/kt[:, None, None, None]
    den = xp.where(gap == 0., 1., gap)
    w = xp.where(gap == 0., 1., -xp.expm1(-gap)/den)
    w *= xp.maximum(p[..., None], p[..., None, :])
    a = centered.reshape(len(kt), len(levels), 3, -1)
    chi = ((a*w.reshape(len(kt), len(levels), 1, -1)) @ a.conj().swapaxes(-1, -2)).real
    return p, free, -mean, (_MU*_CGS/kt[:, None, None, None])*chi


def _scan(xp, energies, zeeman, temperatures, fields, batch_size):
    if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    n = len(energies)
    e = xp.asarray(energies-energies[0])
    z = xp.asarray(zeeman)
    shape = len(temperatures), len(fields)
    # Limit simultaneous n-by-n response terms. Output itself stays on host.
    limit = max(1, (192 << 20)//(256*n*n))
    batch_size = min(batch_size, limit)
    kt = xp.asarray(_KB*temperatures)
    levels = np.empty((len(fields), n))
    populations = np.empty(shape+(n,))
    free = np.empty(shape)
    moment = np.empty(shape+(3,))
    susceptibility = np.empty(shape+(3, 3))
    for start in range(0, len(fields), batch_size):
        sl = slice(start, start+batch_size)
        part = xp.asarray(fields[sl])
        h = xp.diag(e)+(_MU*part @ z.reshape(3, -1)).reshape(-1, n, n)
        if xp is np:
            vals, vecs = xp.linalg.eigh(h)
        else:
            import cupyx
            with cupyx.errstate(linalg='raise'):
                vals, vecs = xp.linalg.eigh(h)
        op = vecs.conj().transpose(0, 2, 1)[:, None] @ z @ vecs[:, None]
        levels[sl] = host(vals)
        nt = max(1, limit//len(part))
        for i in range(0, len(temperatures), nt):
            ts = slice(i, i+nt)
            p, f, m, chi = _response(xp, vals, op, kt[ts])
            populations[ts, sl], free[ts, sl] = host(p), host(f)
            moment[ts, sl], susceptibility[ts, sl] = host(m), host(chi)
    if not all(np.isfinite(a).all() for a in (levels, populations, free, moment, susceptibility)):
        raise FloatingPointError('nonfinite magnetic response')
    return FieldScan(temperatures, fields, levels, populations, free, moment, susceptibility,
                     'cpu' if xp is np else 'gpu')


@dataclass
class MagneticMultiplets(ProjectedMultiplets):
    """Projected electronic states with orbital and spin Zeeman operators.

    orbital, momentum and spin are in the spin-free (root, S, M) basis,
    Cartesian index first, in atomic units. origin is the center of
    nuclear charge in bohr. The finite state manifold is fixed in the field.
    """

    origin: np.ndarray
    spin: np.ndarray
    orbital: np.ndarray
    momentum: np.ndarray
    # Molecule and transition densities of the spin-free basis, for mcd.from_rocis.
    _plane_wave: tuple | None = field(default=None, repr=False, kw_only=True)

    @property
    def weights(self):
        """Spin-free output-root weights of each zero-field mixed level."""
        return np.add.reduceat(abs(self.vectors)**2, self._starts, axis=0)

    def angular_momentum(self, origin=None):
        """Orbital angular momentum in the unmixed basis at a common origin (bohr)."""
        if origin is None:
            return self.orbital
        delta = _xyz(origin, 'origin')-self.origin
        return self.orbital-np.cross(delta, self.momentum, axisa=0, axisb=0, axisc=0)

    def zeeman(self, origin=None):
        """Dimensionless L + g_e S in the zero-field mixed eigenbasis."""
        z = self.angular_momentum(origin)+nist.G_ELECTRON*self.spin
        return self.vectors.conj().T @ z @ self.vectors

    def field_scan(self, temperatures, fields, *, origin=None, device='auto', batch_size=64):
        """Electronic canonical response on the Cartesian product of T and B arrays.

        Temperatures are a vector in K, fields are (nfield,3) in tesla.
        Energies are relative to the lowest mixed state at zero field.
        Output arrays are on the host. device='auto' follows the TDA solver.
        """
        t, b = _temperature(temperatures), _real(fields, 2, 'fields')
        if b.shape[1] != 3:
            raise ValueError('fields must have shape (nfield, 3)')
        xp = _backend(device, self.metadata.get('backend', 'cpu'))
        return _scan(xp, self.energies, self.zeeman(origin), t, b, batch_size)

    def magnetic_response(self, temperature, field=(0., 0., 0.), origin=None, *, device='auto'):
        """Moment in mu_B and differential susceptibility in cgs cm^3/mol at T (K), B (T)."""
        scan = self.field_scan([temperature], [_xyz(field, 'field')], origin=origin, device=device)
        return qdpt.MagneticResponse(scan.levels_eh[0], scan.populations[0, 0],
                                     float(scan.free_energy_eh[0, 0]), scan.moment_mu_b[0, 0],
                                     scan.susceptibility_cm3_mol[0, 0])

    def powder_response(self, temperatures, fields, order=5, origin=None, *, device='auto',
                        batch_size=64):
        """Lebedev average of moment and its field derivative for a fixed powder.

        Both input arrays are vectors. Temperatures are in K and signed
        field strengths in tesla. Increase order to test convergence.
        """
        if not isinstance(order, Integral) or isinstance(order, bool):
            raise ValueError('give a valid integer Lebedev order')
        directions, weights = qdpt._sphere(order)
        magnitudes = _real(fields, 1, 'fields')
        t = _temperature(temperatures)
        xp = _backend(device, self.metadata.get('backend', 'cpu'))
        z = self.zeeman(origin)
        m = np.zeros((len(t), len(magnitudes)))
        chi = np.zeros_like(m)
        # Keep only the integrated response. Avoid retaining the entire
        # temperature-by-orientation-by-state population cube on the host.
        n = len(self.energies)
        block = max(1, _POWDER_BYTES//(8*(n+len(t)*(n+13))))
        count = len(magnitudes)*len(weights)
        for start in range(0, count, block):
            i, j = divmod(np.arange(start, min(start+block, count)), len(weights))
            axes = directions[j]
            fields_xyz = magnitudes[i, None]*axes
            scan = _scan(xp, self.energies, z, t, fields_xyz, batch_size)
            mu = np.einsum('tfa,fa,f->ft', scan.moment_mu_b, axes, weights[j])
            derivative = np.einsum('tfab,fa,fb,f->ft', scan.susceptibility_cm3_mol, axes, axes, weights[j])
            np.add.at(m.T, i, mu)
            np.add.at(chi.T, i, derivative)
        return PowderResponse(t, magnitudes, m, chi, int(order), scan.device)

    def powder_moment(self, temperature, field, order=5, origin=None, *, device='auto'):
        """Longitudinal moment per molecule in mu_B at temperature (K) and field (T)."""
        result = self.powder_response([temperature], [field], order, origin, device=device)
        return float(result.moment_mu_b[0, 0])

    def kramers_g(self, first=0, origin=None, tol=1.e-9):
        """Nonnegative principal g values and lab axes of an isolated Kramers pair."""
        sl, _ = _window(self.energies, first, 2, tol)
        if self.labels[0][1] % 1 != .5 or first % 2 or np.ptp(self.energies[sl]) > tol:
            raise ValueError('select an isolated Kramers doublet')
        z = self.zeeman(origin)[:, sl, sl]
        return _principal(_coefficients(z, qdpt._spin(.5)))

    def spin_hamiltonian(self, parent=0, first=0, origin=None, *, tol=1.e-9, min_weight=.5):
        """Map 2S+1 isolated mixed levels to one nondegenerate spin-free root.

        parent indexes out.roots and first indexes out.energies, both
        zero-based. tol is in Eh. Every normalized combination of selected
        levels must retain at least min_weight on the parent subspace.
        """
        sm._positive(tol, 'tol')
        sm._positive(min_weight, 'min_weight')
        if not 1.e-8 <= min_weight <= 1.:
            raise ValueError('min_weight must be in [1e-8,1]')
        if (not isinstance(parent, Integral) or isinstance(parent, bool)
                or not 0 <= parent < len(self.roots)):
            raise ValueError('parent must index a spin-free output root')
        starts = self._starts
        start = starts[parent]
        s = self.labels[start][1]
        if s == 0:
            raise ValueError('select a parent with nonzero spin')
        for i in starts:
            if i != start and self.labels[i][1] == s and abs(self.spin_free[i]-self.spin_free[start]) <= tol:
                raise ValueError('spin-free parent belongs to a degenerate group')
        n = int(2*s+1)
        sl, gap = _window(self.energies, first, n, tol)
        if s % 1 and (first % 2 or np.any(np.diff(self.energies[sl])[::2] > tol)):
            raise ValueError('select complete Kramers pairs within tol')
        u, sv, vh = np.linalg.svd(self.vectors[start:start+n, sl])
        weights = sv**2
        if weights[-1] < min_weight-1.e-12:
            raise ValueError(f'insufficient parent weight {weights[-1]:.6g}, check parent and first')
        # The polar factor is the closest orthonormal map to the parent.
        q = u @ vh
        z = q @ self.zeeman(origin)[:, sl, sl] @ q.conj().T
        spin = qdpt._spin(s)
        g = _coefficients(z, spin)
        principal, axes = _principal(g)
        residual = np.linalg.norm(z-np.einsum('ab,bij->aij', g, spin))
        zfs = None
        if s >= 1.:
            levels = self.energies[sl]-self.energies[sl.start]
            levels = (levels-levels.mean())*nist.HARTREE2WAVENUMBER
            zfs = qdpt._fit_zfs(spin, (q*levels) @ q.conj().T, float(weights[-1]))
        return SpinHamiltonian(int(parent), int(first), s, weights, gap, z, g, principal,
                               axes, float(residual), zfs)

    def zfs(self, parent=0, first=0, tol=1.e-9, *, min_weight=.5):
        """Selected quadratic zero-field splitting in cm^-1 for S >= 1."""
        result = self.spin_hamiltonian(parent, first, tol=tol, min_weight=min_weight)
        if result.zfs is None:
            raise ValueError('quadratic ZFS requires S >= 1')
        return result.zfs
