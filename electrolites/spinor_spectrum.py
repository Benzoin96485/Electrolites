"""One-electron Dirac spectra and signed multipole oscillator strengths."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import multipole as mp, spinor_multipole as sm, spinor_response as sr
from . import spinor_velocity as sv, x2c_coulomb as fixed, x2c_spinor as sp
from ._population import array_module, host
from ._sf_dhf import adjoint, eigenpairs

__all__ = ['one_electron', 'Spectrum', 'Response']


@dataclass(frozen=True)
class Response:
    """Kramers-averaged susceptibilities. A frequency grid adds a leading axis."""
    frequency: object
    damping: float
    negative: bool
    matrix: object
    dipole_current: object
    velocity: object
    velocity_static: object
    modified_velocity: object
    length_velocity: object

    @property
    def dipole_dipole(self):
        return self.matrix[..., :3, :3]

    @property
    def quadrupole_quadrupole(self):
        if self.matrix.shape[-1] != 9:
            raise ValueError('build the spectrum with quadrupole=True')
        return self.matrix[..., 3:, 3:]


@dataclass(frozen=True)
class Spectrum:
    """Signed energies and summed residues for one isolated Dirac pair.

    Both partners have population 1/2. The first index labels a distinct
    final energy, including its entire unresolved multiplet. Energies,
    moments, residues and oscillator strengths use atomic units.
    """
    pair: int
    epsilon: float
    energy: float
    speed: float
    origin: np.ndarray
    moments: object
    gap: object
    multiplicity: np.ndarray
    nnegative: int
    residue: object
    residual: float
    symmetry_error: float

    def strengths(self, kind='dipole'):
        """Isotropic signed oscillator strengths, including negative energies."""
        xp = array_module(self.residue)
        t = self.residue.real.diagonal(axis1=-2, axis2=-1)
        if kind == 'dipole':
            return (2./3.)*self.gap*t[:, :3].sum(axis=1)
        if kind == 'velocity':
            return (2./3.)*t[:, -3:].sum(axis=1)/self.gap
        if kind != 'quadrupole':
            raise ValueError('choose dipole, velocity or quadrupole')
        if len(self.moments) != 9:
            raise ValueError('build the spectrum with quadrupole=True')
        # Squared norm of the rank-two spherical tensor. The Cartesian
        # Frobenius norm counts each off-diagonal element twice.
        q = self.residue[:, 3:9, 3:9].real
        trace = q[:, :3, :3].sum(axis=(1, 2))
        norm = xp.sum(t[:, 3:6]+2.*t[:, 6:9], axis=1)-trace/3.
        return .6*self.gap*norm

    def sum_rule(self, order=-2, *, kind='dipole', negative=True):
        """Sum f times gap**order. Order -2 gives the static scalar response."""
        if not isinstance(order, Integral) or isinstance(order, bool):
            raise TypeError('use an integer order')
        start = 0 if fixed._boolean(negative, 'negative') else self.nnegative
        value = (self.strengths(kind)[start:]*self.gap[start:]**int(order)).sum()
        if not np.isfinite(float(value)):
            raise ArithmeticError('nonfinite spectral moment')
        return float(value)

    def response(self, frequency=0., *, damping=0., negative=True, max_memory=1024.):
        """Evaluate a scalar or frequency grid without rebuilding the eigensystem.

        negative=False keeps only transitions within the electronic
        manifold of the one-electron Hamiltonian. No SCF projector is
        used. Frequencies are in Hartree and the time factor is exp(-izt).
        """
        xp = array_module(self.gap)
        negative = fixed._boolean(negative, 'negative')
        freq, damping = sr._frequencies(frequency, damping)
        start = 0 if negative else self.nnegative
        g, r = self.gap[start:], self.residue[start:]
        k, n = len(self.moments), freq.size
        budget = 1.e6*fixed._positive(max_memory, 'max_memory')
        need = 16*(n*(k*k+36+5*len(g))+4*len(g)*(k+3)**2)
        if need > budget:
            raise MemoryError(f'frequency response needs {need/1.e6:.2f} MB')
        z = xp.asarray(freq.ravel())+1j*damping
        if not damping and len(g) and float(xp.min(abs(abs(g)-abs(z[:, None])))) < 1.e-10:
            raise ArithmeticError('undamped transition energy, specify positive damping')
        # Time reversal makes like-parity products real and unlike-parity
        # products imaginary. Contract the regular quantities directly.
        denom = (g-z[:, None])*(g+z[:, None])
        even = 2.*g/denom
        vv = r[:, k:, k:].real
        rv = r[:, :3, k:].imag
        electric = r[:, :k, :k].real

        def contract(weight, residue):
            return xp.einsum('wn,nij->wij', weight, residue).reshape(*freq.shape, *residue.shape[1:])

        k0 = xp.einsum('n,nij->ij', 2./g, vv)
        return Response(freq if freq.ndim else float(freq), damping, negative,
                        contract(even, electric), contract(2j*z[:, None]/denom, rv),
                        contract(even, vv), k0, contract(even/g**2, vv), contract(even/g, rv))


def _system(mol, pair, light_speed, gpu, field, origin, qfield, max_memory):
    if not isinstance(pair, Integral) or isinstance(pair, bool) or pair < 0:
        raise ValueError('pair must be a nonnegative integer')
    args = fixed._helper(mol, False, light_speed, gpu, field, origin)
    budget = mol.max_memory if max_memory is None else fixed._positive(max_memory, 'max_memory')
    if mol.nelectron != 1:
        raise ValueError('the one-electron solver requires exactly one electron')
    if pair >= mol.nao:
        raise ValueError('pair outside the electronic space')
    need = 16*72*(4*mol.nao)**2
    if need > budget*1.e6:
        raise MemoryError(f'one-electron eigensystem needs {need/1.e6:.2f} MB')
    return sp._Core(*args, budget, qfield)


def _refine(h, energy, vec):
    """Resolve nearby doublets in a local energy frame.

    A large upper cutoff can bury fine structure in the absolute error
    of a dense eigensolve. The ordinary RKB correction skips mixing
    inside close groups. Diagonalize their projected residuals, keeping
    both members of each pair, before assigning individual strengths.
    """
    xp = array_module(h)
    levels = energy.reshape(-1, 2).mean(axis=1)
    width = max(2.e-6, 2.e-10*np.max(abs(energy)))
    edges = np.r_[0, 2+2*np.flatnonzero(np.diff(levels) > width), len(energy)]
    if np.all(np.diff(edges) == 2):
        return
    e = xp.asarray(energy)
    residual = h @ vec - vec*e
    for i, j in zip(edges[:-1], edges[1:], strict=True):
        if j-i == 2:
            continue
        block = vec[:, i:j]
        center = energy[i]
        local = adjoint(block) @ residual[:, i:j] + xp.diag(e[i:j]-center)
        delta, rot = xp.linalg.eigh(sp._hermitian(local))
        e[i:j] = center+delta
        vec[:, i:j] = block @ rot
    energy[:] = host(e)


def _polish(h, u, index, epsilon):
    """Correct an isolated doublet by a constrained inverse iteration.

    This deals with very tight nuclear functions when the absolute
    scale of the full spectrum obscures the low-energy eigenvectors.
    A rank-two unitary reflector transports the entire complement.
    """
    xp = array_module(h)
    o = u[:, index:index+2]
    n = len(h)
    b = xp.empty((n+2, n+2), dtype=h.dtype)
    b[:n, :n] = h
    axis = xp.arange(n)
    b[axis, axis] -= epsilon
    b[:n, n:] = o
    b[n:, :n] = adjoint(o)
    b[n:, n:] = 0.
    w = xp.max(abs(b), axis=1)**-.5
    b *= w[:, None]
    b *= w
    rhs = xp.zeros((n+2, 2), dtype=h.dtype)
    rhs[:n] = epsilon*o - h @ o
    step = (w[:, None]*xp.linalg.solve(b, w[:, None]*rhs))[:n]
    if not float(xp.linalg.norm(step)) < .01:
        raise ArithmeticError('ill-resolved initial Dirac subspace')
    a = o+step
    root = xp.linalg.cholesky(adjoint(a) @ a)
    corrected = a @ xp.linalg.inv(adjoint(root))
    both = o+corrected
    y = xp.linalg.inv(adjoint(both) @ o)
    u -= (both @ y) @ (adjoint(both) @ u)
    return .5*float(xp.trace(adjoint(o) @ (h @ o)).real)


def _states(sys, pair):
    xp = sys.xp
    n, c = sys.m, sys.c
    e, u = eigenpairs(sys.h[None])
    e, u = host(e[0]), u[0]
    _refine(sys.h, e, u)
    if not e[n-1] < -c*c < e[n]:
        raise ValueError('the RKB spectra are not separated at -c^2')
    i = n+2*int(pair)
    eps = float(e[i:i+2].mean())
    tol = 1.e-8*max(1., abs(eps))
    if abs(e[i]-e[i+1]) > tol:
        raise ArithmeticError('split Kramers pair')
    if np.count_nonzero(abs(e-eps) < tol) != 2:
        raise ValueError('choose a pair isolated from all other levels')
    o = u[:, i:i+2]
    residual = float(xp.linalg.norm(sys.h@o-eps*o))
    if residual > 2.e-3*tol:
        for _ in range(3):
            eps = _polish(sys.h, u, i, eps)
            residual = float(xp.linalg.norm(sys.h@o-eps*o))
            if residual < 2.e-3*tol:
                break
        defect = adjoint(o) @ u
        defect[:, i:i+2] -= xp.eye(2)
        if not float(xp.linalg.norm(defect)) < 1.e-10:
            raise ArithmeticError('lost orthogonality in the Dirac subspace')
    if not residual < tol:
        raise ArithmeticError('inaccurate Dirac eigenvectors')
    rest = np.r_[0:i, i+2:len(e)]
    return eps, o, u[:, xp.asarray(rest)], e[rest]-eps, residual


def _levels(gap):
    """Coalesce unresolved final manifolds without splitting Kramers pairs."""
    a = gap.reshape(-1, 2)
    scale = np.maximum(1., np.max(abs(a), axis=1))
    if np.any(abs(a[:, 0]-a[:, 1]) > 1.e-8*scale):
        raise ArithmeticError('split final Kramers pair')
    energy = a.mean(axis=1)
    step = 1.e-10*np.maximum(scale[1:], scale[:-1])
    starts = np.r_[0, 1+np.flatnonzero(np.diff(energy) > step)]
    count = np.diff(np.r_[starts, len(energy)])
    return np.add.reduceat(energy, starts)/count, 2*count


def one_electron(mol, *, pair=0, quadrupole=True, light_speed=None, gpu=False,
                 field=(0., 0., 0.), origin=(0., 0., 0.), qfield=None, max_memory=None):
    """Build a reusable one-electron spectrum without two-electron integrals.

    pair is the zero-based electronic Kramers pair, after the negative
    manifold. The electric operators are x,y,z and optionally xx,yy,zz,
    xy,xz,yz. The last three operators in residue are always c alpha.
    """
    quadrupole = fixed._boolean(quadrupole, 'quadrupole')
    sys = _system(mol, pair, light_speed, gpu, field, origin, qfield, max_memory)
    xp = sys.xp
    epsilon, o, v, gap, residual = _states(sys, pair)
    mean, count = _levels(gap)
    electric = sr._electric(sys, sys.origin) @ o
    if quadrupole:
        # Apply the potential only to the two initial columns before
        # projecting the differentiated basis back to the AO frame.
        raw = sys.ao @ o
        rr = xp.asarray(mp._operators(sys.mol, sys.origin)[3:])
        ll = (rr[:, None] @ raw[:sys.m].reshape(2, sys.n, 2)).reshape(6, sys.m, 2)
        ss = sm._small(sys, sys.origin, raw[sys.m:])
        quad = sys.ao.T @ xp.concatenate((ll, ss), axis=1)
        electric = xp.concatenate((electric, quad))
    k = len(electric)
    nuclear = xp.asarray(mp._nuclear(sys.mol, sys.origin))[:k]
    moments = nuclear-.5*xp.trace(adjoint(o) @ electric, axis1=1, axis2=2).real
    action = xp.concatenate((electric, sv._dirac(sys) @ o))
    vo = (adjoint(v) @ action).transpose(1, 0, 2)
    residue = .5*xp.einsum('nia,nja->nij', vo.conj(), vo)
    # Only subsets spanning a whole fixed-energy manifold have invariant
    # strengths. Reduce them before testing the time-reversal parity.
    bins = xp.asarray(np.repeat(np.arange(len(count)), count))
    project = (xp.arange(len(count))[:, None] == bins).astype(xp.float64)
    residue = (project @ residue.reshape(len(gap), -1)).reshape(-1, k+3, k+3)
    error = max(float(xp.max(abs(residue[:, :k, :k].imag))),
                float(xp.max(abs(residue[:, k:, k:].imag))),
                float(xp.max(abs(residue[:, :k, k:].real))))
    nnegative = int(np.searchsorted(np.cumsum(count), sys.m)+1)
    if sum(count[:nnegative]) != sys.m:
        raise ArithmeticError('initial and negative spectra overlap')
    return Spectrum(int(pair), epsilon, epsilon+sys.nuclear, sys.c, sys.origin.copy(),
                    moments, xp.asarray(mean), count, nnegative, residue, residual, error)
