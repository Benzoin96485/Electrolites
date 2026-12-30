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
from .vibrational_average import _array, _omega
from .vibrational_rotor import _constants

__all__ = ['spectrum', 'from_scf', 'band', 'fundamental']


def _axes(terms, linear):
    n = 2 if linear else 3
    axes = _array(terms.get('axes'), 'axes', (3, n))
    if not np.allclose(axes.T @ axes, np.eye(n), atol=1.e-10, rtol=0.):
        raise ValueError('orthonormal Cartesian axes required')
    if not linear and np.linalg.det(axes) < 0:
        raise ValueError('use a right-handed body frame')
    return axes


def _dipole(terms, dipole, frame, linear):
    """Use right-handed body axes a=z, b=x, c=y."""
    if frame == 'body':
        if linear:
            return np.array([_array(dipole, 'axial dipole', ()).item(), 0., 0.])
        return _array(dipole, 'dipole', (3,))
    if frame != 'cartesian':
        raise ValueError("frame must be 'body' or 'cartesian'")
    mu = _array(dipole, 'Cartesian dipole', (3,))
    axes = _axes(terms, linear)
    if linear:
        if np.linalg.norm(mu @ axes) > 1.e-8*np.linalg.norm(mu)+1.e-11:
            raise ValueError('a linear l=0 rotor requires an axial dipole')
        return np.array([mu @ np.cross(*axes.T), 0., 0.])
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


def _exchange_tensor(tau, axis):
    """Check C2 invariance and remove numerical noise in forbidden entries."""
    if (len(tau) != 3 or not isinstance(axis, Integral) or isinstance(axis, bool)
            or not 0 <= axis <= 2):
        raise ValueError('exchange_axis must be a principal axis (0, 1, 2) of a nonlinear rotor')
    sign = np.full(3, -1)
    sign[axis] = 1
    odd = np.einsum('a,b,c,d->abcd', sign, sign, sign, sign) < 0
    if abs(tau[odd]).max() > 1.e-8*abs(tau).max():
        raise ValueError('distortion tensor breaks the specified half-turn symmetry')
    return np.where(odd, 0., tau)


def _half_turn(j, axis):
    """Orthonormal even and odd bases of the exchange rotation, J>0.

    Rotation by pi about a gives (-1)^K. About b it sends K to -K with
    phase (-1)^J. About c the phase is (-1)^(J-K). All use integer J.
    """
    u = np.eye(2*j+1)
    if axis == 0:
        even = np.arange(-j, j+1) % 2 == 0
        return u[:, even], u[:, ~even]
    phase = (-1)**j
    if axis == 2:
        phase *= (-1)**np.arange(1, j+1)
    a, b = u[:, j+1:], phase*u[:, j-1::-1]
    pair = [(a+b)/np.sqrt(2), (a-b)/np.sqrt(2)]
    pair[j % 2] = np.column_stack([u[:, j], pair[j % 2]])
    return pair


def _shell(b, tau, j, limit, axis):
    """Blocks (energies, eigenvectors, parity) for one M, plus max |<V>/<Hrigid>|."""
    if j == 0:
        return [(np.zeros(1), np.ones((1, 1)), 1)], 0.
    if len(b) == 2:
        jj = j*(j+1)
        h = b.mean()*jj
        v = tau[0, 0, 0, 0]*jj**2/4
        fraction = abs(v/h)
        blocks = [(np.array([h+v]), np.ones((1, 1)), 1)]
    else:
        h, v = rd._operators(b, tau, rd._angular(j))
        fraction = abs(eigvalsh(v, h)).max()
        if axis is None:
            blocks = [(*np.linalg.eigh(h+v), 1)]
        else:
            blocks = []
            for parity, u in zip((1, -1), _half_turn(j, axis)):
                value, vectors = np.linalg.eigh(u.T @ (h+v) @ u)
                blocks.append((value, u @ vectors, parity))
    if not np.isfinite(fraction) or fraction > limit:
        raise ValueError(f'quartic fraction {fraction:.3g} exceeds {limit:g} at J={j}')
    return blocks, fraction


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


def _couplings(op, final, initial, triangular):
    """Frobenius norms between entire degenerate subspaces."""
    vf, rows, i = final
    vi, cols, k = initial
    strength = abs(vf.conj().T @ op @ vi)**2
    strength = np.add.reduceat(strength, rows, axis=0)
    strength = np.add.reduceat(strength, cols, axis=1)
    if triangular:
        row, col = np.tril_indices(len(rows), -1)
    else:
        row, col = np.indices(strength.shape).reshape(2, -1)
    return row+i, col+k, strength[row, col]


def _settings(max_j, distortion, max_fraction, energy_tol, strength_tol):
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
    return max_j, limit, etol, stol


def _input(terms, rotational, distortion):
    if not isinstance(terms, Mapping) or 'reduction' in terms:
        raise ValueError('supply an unreduced rotor in the same frame as its dipole')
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
    return b, tau


def _levels(b, tau, max_j, limit, etol, axis):
    energies, widths, degeneracy, js, fractions, shells = [], [], [], [], [], []
    parity = []
    if axis is not None:
        tau = _exchange_tensor(tau, axis)
    previous = None
    for j in range(max_j+1):
        blocks, fraction = _shell(b, tau, j, limit, axis)
        # Follow the two shell extrema before any resolution grouping.
        # Individual inner levels can cross on an asymmetric top.
        low = min(e[0] for e, _, _ in blocks)
        high = max(e[-1] for e, _, _ in blocks)
        if previous is not None and (low <= previous[0] or high <= previous[1]):
            raise ValueError(f'rotational shell reaches centrifugal turnover at J={j}')
        previous = low, high
        fractions.append(fraction)
        tol = max(etol, 64*np.finfo(float).eps*high)
        # Group within each symmetry block, then restore energy order.
        groups = []
        for e, v, sign in blocks:
            for i, n, centre, spread in zip(*_groups(e, tol)):
                groups.append((centre, spread, sign, v[:, i:i+n]))
        groups.sort(key=lambda x: x[0])
        start = len(energies)
        counts = []
        for centre, spread, sign, v in groups:
            energies.append(centre)
            widths.append(spread)
            parity.append(sign)
            counts.append(v.shape[1])
            degeneracy.append(v.shape[1]*(2*j+1))
            js.append(j)
        vectors = np.column_stack([g[3] for g in groups])
        shells.append((vectors, np.cumsum([0]+counts[:-1]), start))
    energy, js = np.array(energies), np.array(js)
    levels = dict(j=js, energy=energy, width=np.array(widths), degeneracy=np.array(degeneracy))
    if axis is not None:
        levels.update(exchange_axis=int(axis), parity=np.array(parity))
    return levels, shells, np.array(fractions)


def spectrum(terms, dipole, max_j, *, frame='body', rotational=None, distortion=True,
             max_fraction=.1, energy_tol=0., strength_tol=1.e-14, exchange_axis=None):
    """Compute positive-frequency pure rotational electric dipole lines.

    Supply the unreduced output of rotor_distortion.tensor or an equivalent
    mapping with 'rotational' and 'tau' in hartree. Both states must have
    J <= max_j. In the body frame dipole is a real (a,b,c) vector in e bohr
    for a top, a scalar along the axis for a linear l=0 molecule. With
    frame='cartesian', supply a vector in the axes of the input geometry.

    Optional rotational constants replace the quadratic coefficients in
    their original axes, in hartree. Set distortion=False for a rigid
    comparison. Reject any shell with a quartic-to-rigid energy ratio
    above max_fraction or non-increasing extremal energies. The two
    terms are diagonalised together.

    Level indices are in order of increasing J and then energy. Groups of
    width <= energy_tol (hartree, with a machine-precision floor) within
    a J shell are summed as multiplets. strength sums both magnetic
    degeneracies and three laboratory polarizations, in (e bohr)^2. Lines
    of strength <= strength_tol times |dipole|^2 are discarded. Nuclear
    spin weights, temperature and higher-order dipole terms are excluded.
    For a nonlinear top, exchange_axis=0, 1 or 2 resolves even and odd
    levels under a half turn about a, b or c even at exact degeneracy.
    """
    max_j, limit, etol, stol = _settings(max_j, distortion, max_fraction,
                                         energy_tol, strength_tol)
    b, tau = _input(terms, rotational, distortion)
    linear = len(b) == 2
    mu = _dipole(terms, dipole, frame, linear)
    levels, shells, fractions = _levels(b, tau, max_j, limit, etol, exchange_axis)
    energy, js = levels['energy'], levels['j']
    pairs = []
    for j in range(1, max_j+1):
        if not linear:
            op = _operator(j, mu, True, False)
            pairs.append(_couplings(op, shells[j], shells[j], True))
        op = _operator(j-1, mu, False, linear)
        pairs.append(_couplings(op, shells[j], shells[j-1], False))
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
                quartic_fraction=fractions)


def from_scf(mf, max_j, *, mass=None, gradient_tol=1.e-5, **options):
    """Equilibrium rotor and electronic plus nuclear dipole about the mass centre."""
    from .multipole import moments

    mass = _array(an._mass(mf.mol, mass), 'mass', (mf.mol.natm,))
    terms = rd.from_scf(mf, mass=mass, gradient_tol=gradient_tol)
    centre = np.average(mf.mol.atom_coords(), weights=mass, axis=0)
    mu = moments(mf, origin=centre)['dipole']
    return spectrum(terms, mu, max_j, frame='cartesian', **options)


def _common_frame(lower, upper, linear, tau):
    """Check supplied principal axes and put the upper tensor in the lower frame."""
    if 'axes' not in lower and 'axes' not in upper:
        # The user supplies all components in one common body frame.
        return tau
    if 'axes' not in lower or 'axes' not in upper:
        raise ValueError('supply the axes for both rotors or specify both in one body frame')
    x, y = (_axes(terms, linear) for terms in (lower, upper))
    transform = x.T @ y
    if linear:
        if abs(np.cross(*x.T) @ y).max() > 1.e-9:
            raise ValueError('linear rotors must have the same molecular axis')
        return tau
    sign = np.sign(np.diag(transform))
    if not np.allclose(transform, np.diag(sign), rtol=0., atol=1.e-9):
        raise ValueError('rotors must have the same ordered principal axes up to sign')
    return tau*np.einsum('i,j,k,l->ijkl', sign, sign, sign, sign)


def band(lower, upper, origin, dipole, max_j, *, frame='body',
         lower_rotational=None, upper_rotational=None, distortion=True,
         max_fraction=.1, energy_tol=0., strength_tol=1.e-14, exchange_axis=None):
    """Resolve one isolated vibrational band into spin-free P, Q and R lines.

    origin is the positive J=0 band energy in hartree. The real vibrational
    transition dipole is in e bohr. Both unreduced rotors must be expressed
    in the same axes. Body components refer to the lower rotor. If Cartesian
    axes are supplied for both, verify their alignment and allow column-sign
    choices. Linear states have l=0 and only an axial transition is supported.

    max_j bounds the initial J. Include final shells through max_j+1 so that
    every initial level has a complete sum over final strengths. Energies in
    lower_levels and upper_levels are relative to the corresponding band
    origin. A resolved line with a nonpositive absorption energy is an error.
    See spectrum() for units, thresholds and exchange_axis. The same
    half turn must be a symmetry of both manifolds.
    """
    origin = an._number(origin, 'origin')
    if origin == 0:
        raise ValueError('origin must be a positive band energy in hartree')
    max_j, limit, etol, stol = _settings(max_j, distortion, max_fraction,
                                        energy_tol, strength_tol)
    bl, tl = _input(lower, lower_rotational, distortion)
    bu, tu = _input(upper, upper_rotational, distortion)
    if bl.shape != bu.shape:
        raise ValueError('the two states must be of the same rotor type')
    linear = len(bl) == 2
    tu = _common_frame(lower, upper, linear, tu)
    mu = _dipole(lower, dipole, frame, linear)
    initial, left, fl = _levels(bl, tl, max_j, limit, etol, exchange_axis)
    final, right, fu = _levels(bu, tu, max_j+1, limit, etol, exchange_axis)
    pairs = []
    for j, src in enumerate(left):
        if j:
            op = _operator(j-1, mu, False, linear).conj().T
            pairs.append(_couplings(op, right[j-1], src, False))
            if not linear:
                op = _operator(j, mu, True, False)
                pairs.append(_couplings(op, right[j], src, False))
        op = _operator(j, mu, False, linear)
        pairs.append(_couplings(op, right[j+1], src, False))
    hi, lo, strength = (np.concatenate(x) for x in zip(*pairs))
    total = np.bincount(lo, weights=strength, minlength=len(initial['energy']))
    target = initial['degeneracy']*(mu @ mu)
    if not np.allclose(total, target, rtol=1.e-10, atol=0.):
        raise ArithmeticError('incomplete rovibrational line strength sum')

    ei, ef = initial['energy'][lo], origin+final['energy'][hi]
    freq = ef-ei
    bright = strength > stol*(mu @ mu)
    floor = np.maximum(etol, 64*np.finfo(float).eps*np.maximum(ei, ef))
    if np.any(bright & (freq <= floor)):
        raise ValueError('nonpositive or unresolved band transition, check origin and max_j')
    idx = np.flatnonzero(bright)
    idx = idx[np.argsort(freq[idx], kind='stable')]
    lo, hi, freq = lo[idx], hi[idx], freq[idx]
    dj = final['j'][hi]-initial['j'][lo]
    return dict(lower_levels=initial, upper_levels=final, lower=lo, upper=hi,
                origin=origin, energy=freq, wavenumber=freq*an.CM, delta_j=dj,
                branch=np.array(['P', 'Q', 'R'])[dj+1], strength=strength[idx],
                strength_sum=total, dipole=mu.copy(), lower_rotational=bl.copy(),
                upper_rotational=bu.copy(), lower_quartic_fraction=fl,
                upper_quartic_fraction=fu)


def fundamental(ff, mode, max_j, *, distortion=True, max_fraction=.1,
                energy_tol=0., strength_tol=1.e-14, exchange_axis=None):
    """Single isolated fundamental of an anharmonic.force_field, mode zero-based.

    Use the default GVPT2 state space to check isolation before combining
    the single-mode rotation-vibration constants with a transition dipole.
    Use B0 and B0-alpha in a common equilibrium frame with one quartic
    tensor. Reject degenerate, mixed and incomplete fundamental states.
    This check is limited to states and couplings in the default field
    calculation. See band() for the rotational parameters and units.
    """
    w = _omega(ff)
    if (not isinstance(mode, Integral) or isinstance(mode, bool)
            or mode < 0 or mode >= len(w)):
        raise ValueError('mode must be a zero-based vibrational index')
    i = int(mode)
    if np.any(abs(np.delete(w, i)-w[i]) <= an.DEGENERATE):
        raise ValueError('fundamental requires an isolated harmonic mode')
    if not ff.get('has_dipole', False):
        raise ValueError('a force field with a dipole surface is required')
    t = rd.tensor(ff)
    vib = an.vpt2(ff)
    if vib['labels'][i] in vib['incomplete']:
        raise ValueError('the selected fundamental belongs to an incomplete polyad')
    # B0-alpha is a product-state quantity. The orthogonal projection
    # avoids subtracting nearly equal squares for an isolated root.
    c = vib['vectors'][:, i]
    weight = c[i]**2
    if np.linalg.norm(np.delete(c, i)) > np.sqrt(np.finfo(float).eps):
        raise ValueError(f'mixed GVPT2 fundamental (product-state weight {weight:.8f})')
    energy = vib['energy']/an.CM
    if np.any(abs(np.delete(energy, i)-energy[i]) <= an.DEGENERATE):
        raise ValueError('selected GVPT2 level is not isolated')
    b0 = vib['rotational_0']/an.CM
    bv = b0-vib['alpha'][i]/an.CM
    result = band(t, t, energy[i], vib['moment'][i], max_j, frame='cartesian',
                  lower_rotational=b0, upper_rotational=bv, distortion=distortion,
                  max_fraction=max_fraction, energy_tol=energy_tol, strength_tol=strength_tol,
                  exchange_axis=exchange_axis)
    return dict(result, mode=i, state_weight=weight)
