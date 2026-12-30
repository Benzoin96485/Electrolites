"""Field-free electric dipole lines of low-J rotors (I13).

Energies in hartree, wavenumbers in cm^-1 and dipoles in e bohr.
The quartic model and line strength convention are in M3_ROTOR_LINES.md.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
from scipy.linalg import eigvalsh

from . import anharmonic as an
from . import rotor_distortion as rd
from .vibrational_average import _array
from .vibrational_rotor import _constants

__all__ = ['spectrum', 'from_scf']


def _dipole(terms, dipole, frame, linear):
    """Use right-handed body axes a=z, b=x, c=y."""
    if frame == 'body':
        if linear:
            return np.array([_array(dipole, 'axial dipole', ()).item(), 0., 0.])
        return _array(dipole, 'dipole', (3,))
    if frame != 'cartesian':
        raise ValueError("frame must be 'body' or 'cartesian'")
    mu = _array(dipole, 'Cartesian dipole', (3,))
    n = 2 if linear else 3
    axes = _array(terms.get('axes'), 'axes', (3, n))
    if not np.allclose(axes.T @ axes, np.eye(n), atol=1.e-10, rtol=0.):
        raise ValueError('orthonormal Cartesian axes required')
    if linear:
        if np.linalg.norm(mu @ axes) > 1.e-8*np.linalg.norm(mu)+1.e-11:
            raise ValueError('a linear l=0 rotor requires an axial dipole')
        return np.array([mu @ np.cross(*axes.T), 0., 0.])
    if np.linalg.det(axes) < 0:
        raise ValueError('use a right-handed body frame')
    return mu @ axes


def _operator(j, mu, same, linear):
    """Direction cosines with M and lab polarizations already summed.

    Rows are in J'=J or J'=J+1, columns in J. The scalar M factor is
    incorporated in the amplitude before taking its absolute square.
    """
    if linear:
        return np.array([[0. if same else mu[0]*np.sqrt(j+1)]])
    if same:
        # Called only for J >= 1. The sign of i for the c axis follows
        # [Ja,Jb]=-i Jc, as in rotor_distortion._angular.
        return np.sqrt((2*j+1)/(j*(j+1)))*np.einsum('a,aij->ij', mu, rd._angular(j))
    p = j+1
    k = np.arange(-j, j+1)
    i = k+j
    a, b, c = mu
    op = np.zeros((2*j+3, 2*j+1), dtype=complex)
    op[i+1, i] = a*np.sqrt((p-k)*(p+k)/p)
    for s in (-1, 1):
        op[i+1+s, i] = -.5*(s*b+1j*c)*np.sqrt((p+s*k)*(p+s*k+1)/p)
    return op


def _shell(b, tau, j, limit):
    """Eigenstates for one M and maximum |<V>/<Hrigid>| over this J."""
    if j == 0:
        return np.zeros(1), np.ones((1, 1)), 0.
    if len(b) == 2:
        jj = j*(j+1)
        h = b.mean()*jj
        v = tau[0, 0, 0, 0]*jj**2/4
        fraction = abs(v/h)
        value, vectors = np.array([h+v]), np.ones((1, 1))
    else:
        h, v = rd._operators(b, tau, rd._angular(j))
        fraction = abs(eigvalsh(v, h)).max()
        value, vectors = np.linalg.eigh(h+v)
    if not np.isfinite(fraction) or fraction > limit:
        raise ValueError(f'quartic fraction {fraction:.3g} exceeds {limit:g} at J={j}')
    return value, vectors, fraction


def _groups(energy, tol):
    """Cluster consecutive eigenvalues by total spread, without chaining."""
    start = [0]
    for i in range(1, len(energy)):
        if energy[i]-energy[start[-1]] > tol:
            start.append(i)
    counts = np.diff(start+[len(energy)])
    centres = np.add.reduceat(energy, start)/counts
    widths = energy[np.cumsum(counts)-1]-energy[start]
    return start, counts, centres, widths


def _couplings(op, final, initial, same):
    """Frobenius norms between entire degenerate subspaces."""
    vf, rows, i = final
    vi, cols, k = initial
    strength = abs(vf.conj().T @ op @ vi)**2
    strength = np.add.reduceat(strength, rows, axis=0)
    strength = np.add.reduceat(strength, cols, axis=1)
    if same:
        row, col = np.tril_indices(len(rows), -1)
    else:
        row, col = np.indices(strength.shape).reshape(2, -1)
    return row+i, col+k, strength[row, col]


def spectrum(terms, dipole, max_j, *, frame='body', rotational=None, distortion=True,
             max_fraction=.1, energy_tol=0., strength_tol=1.e-14):
    """Compute positive-frequency pure rotational electric dipole lines.

    Supply the unreduced output of rotor_distortion.tensor or an equivalent
    mapping with 'rotational' and 'tau' in hartree. Both states must have
    J <= max_j. In the body frame dipole is a real (a,b,c) vector in e bohr
    for a top, a scalar along the axis for a linear l=0 molecule. With
    frame='cartesian', supply a vector in the axes of the input geometry.

    Optional rotational constants replace the quadratic coefficients in
    their original axes, in hartree. Set distortion=False for a rigid
    comparison. Reject any shell with a quartic-to-rigid energy ratio
    above max_fraction. The two terms are diagonalised together.

    Level indices are in order of increasing J and then energy. Groups of
    width <= energy_tol (hartree, with a machine-precision floor) within
    a J shell are summed as multiplets. strength sums both magnetic
    degeneracies and three laboratory polarizations, in (e bohr)^2. Lines
    of strength <= strength_tol times |dipole|^2 are discarded. Nuclear
    spin weights, temperature and higher-order dipole terms are excluded.
    """
    if not isinstance(terms, Mapping) or 'reduction' in terms:
        raise ValueError('supply an unreduced rotor in the same frame as its dipole')
    if not isinstance(max_j, Integral) or isinstance(max_j, bool) or max_j < 0:
        raise ValueError('max_j must be a nonnegative integer')
    max_j = int(max_j)
    if not isinstance(distortion, bool):
        raise ValueError('distortion must be boolean')
    limit = an._number(max_fraction, 'max_fraction')
    if not 0 < limit < 1:
        raise ValueError('max_fraction must lie strictly between zero and one')
    etol = an._number(energy_tol, 'energy_tol')
    stol = an._number(strength_tol, 'strength_tol')
    if distortion:
        b, tau = rd._parameters(terms)
    else:
        b = _constants(terms.get('rotational'))
        tau = np.zeros((len(b),)*4)
    linear = len(b) == 2
    if 'rotor' in terms and terms['rotor'] != ('linear' if linear else 'nonlinear'):
        raise ValueError('rotor type is inconsistent with the rotational constants')
    if rotational is not None:
        new = _constants(rotational)
        if new.shape != b.shape:
            raise ValueError('replacement constants must use the original axes')
        b = new
    mu = _dipole(terms, dipole, frame, linear)
    energies, widths, degeneracy, js, fractions, pairs = [], [], [], [], [], []
    previous = None
    for j in range(max_j+1):
        e, v, fraction = _shell(b, tau, j, limit)
        fractions.append(fraction)
        tol = max(etol, 64*np.finfo(float).eps*e[-1])
        first, counts, centres, spread = _groups(e, tol)
        current = (v, first, len(energies))
        energies.extend(centres)
        widths.extend(spread)
        degeneracy.extend(counts*(2*j+1))
        js.extend([j]*len(first))
        if j:
            if not linear:
                op = _operator(j, mu, True, False)
                pairs.append(_couplings(op, current, current, True))
            op = _operator(j-1, mu, False, linear)
            pairs.append(_couplings(op, current, previous, False))
        previous = current

    energy, js = np.array(energies), np.array(js)
    levels = dict(j=js, energy=energy, width=np.array(widths), degeneracy=np.array(degeneracy))
    if pairs:
        a, bidx, s = (np.concatenate(x) for x in zip(*pairs))
        up = energy[a] > energy[bidx]
        lo, hi = np.where(up, bidx, a), np.where(up, a, bidx)
        freq = energy[hi]-energy[lo]
        threshold = np.maximum(etol, 64*np.finfo(float).eps*energy[hi])
        idx = np.flatnonzero((freq > threshold) & (s > stol*(mu @ mu)))
        idx = idx[np.argsort(freq[idx], kind='stable')]
        lo, hi, s = lo[idx], hi[idx], s[idx]
    else:
        lo = hi = np.empty(0, dtype=int)
        s = np.empty(0)
    freq = energy[hi]-energy[lo]
    return dict(levels=levels, lower=lo, upper=hi, energy=freq, wavenumber=freq*an.CM,
                strength=s, delta_j=js[hi]-js[lo], rotational=b.copy(), dipole=mu.copy(),
                quartic_fraction=np.array(fractions))


def from_scf(mf, max_j, *, mass=None, gradient_tol=1.e-5, **options):
    """Equilibrium rotor and electronic plus nuclear dipole about the mass centre."""
    from .multipole import moments

    mass = _array(an._mass(mf.mol, mass), 'mass', (mf.mol.natm,))
    terms = rd.from_scf(mf, mass=mass, gradient_tol=gradient_tol)
    centre = np.average(mf.mol.atom_coords(), weights=mass, axis=0)
    mu = moments(mf, origin=centre)['dipole']
    return spectrum(terms, mu, max_j, frame='cartesian', **options)
