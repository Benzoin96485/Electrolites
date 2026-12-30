"""Harmonic quartic centrifugal distortion in the equilibrium body frame.

All energies and distortion constants are in hartree. Angular momenta
are dimensionless. See docs/M3_ROTOR_DISTORTION.md for the conventions
and the low-J range of the expansion.
"""
from numbers import Integral

import numpy as np
from pyscf.data import nist

from . import anharmonic as an
from ._harmonic_modes import _internal, _normal_modes
from ._nuclear_response import _nuclear, _origin
from ._polar_response import _orbitals
from ._population import host
from .vibrational_average import _array, _directions, _gradient, _omega
from .vibrational_rotor import _constants

__all__ = ['from_hessian', 'from_scf', 'tensor', 'block']


def _geometry(coords, mass):
    x = _array(coords, 'coords')
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or np.all(x == x[0]):
        raise ValueError('expected distinct molecular coordinates in (atom, xyz) order')
    mass = _array(mass, 'mass', (len(x),))
    if np.any(mass <= 0):
        raise ValueError('expected positive isotope masses in amu')
    return x, mass


def from_hessian(coords, mass, hessian):
    """Build a distortion tensor at a stationary minimum from a Cartesian Hessian.

    Supply coordinates in bohr, isotope masses in amu, and a (3N,3N) or
    (atom,atom,xyz,xyz) Hessian in Eh/bohr**2. The caller checks stationarity.
    """
    x, mass = _geometry(coords, mass)
    h = an._cartesian(hessian, len(x), 'Hessian')
    w, u = _normal_modes(x, mass, h)
    if np.any(w <= an.DEGENERATE):
        raise ValueError(f'not a minimum: lowest frequency {w.min()*an.CM:.1f} cm^-1')
    d = u.reshape(len(w), -1, 3)/np.sqrt(nist.AMU2AU*mass[:, None]*w[:, None, None])
    return tensor(dict(coords=x, mass=mass, omega=w, displacement=d))


def _response_hessian(mf, xp):
    """Build a Hessian with the residual-checked orbital response of VPT2."""
    driver = mf.Hessian()
    orbitals = _orbitals(mf, xp)
    restricted = orbitals[3]
    coeff, occ, energy = xp.asarray(mf.mo_coeff), host(mf.mo_occ), xp.asarray(mf.mo_energy)
    h1 = driver.make_h1(mf.mo_coeff, mf.mo_occ)
    kwargs = dict(h1ao=h1) if xp is np else dict(h1mo=h1)
    if restricted:
        coeff, occ, energy, h1 = coeff[None], occ[None], energy[None], [h1]
    ei = [e[w > 0] for e, w in zip(energy, occ)]
    ds = -xp.asarray(mf.mol.intor('int1e_ipovlp', comp=3))
    mo, de, residual = _nuclear(mf, orbitals, coeff, occ, ei, ds, h1, xp, 1.e-11, 80)
    if restricted:
        mo, de = mo[0], de[0]
    h = host(driver.hess_elec(mo1=mo, mo_e1=de, **kwargs))+driver.hess_nuc(mf.mol)
    if mf.do_disp():
        h += driver.get_dispersion()
    return h, residual


def from_scf(mf, *, mass=None, gradient_tol=1.e-5):
    """Evaluate a gradient and one equilibrium Hessian on the SCF backend.

    The returned response_residual is the maximum absolute error in
    the projected orbital response equations (atomic units).
    """
    from .multipole import _reference

    xp = _reference(mf, 1.e-11, 80)
    if (mf.mol.natm < 2 or mf.mol.symmetry or hasattr(mf, 'field_components')
            or getattr(mf, 'with_df', None) is not None):
        raise NotImplementedError('use a molecule without symmetry, external fields or density fitting')
    if mf.istype('UHF') and tuple(host(mf.mo_occ).sum(axis=1)) != tuple(mf.mol.nelec):
        raise ValueError('set the molecular spin to match the unrestricted occupations')
    tol = an._number(gradient_tol, 'gradient_tol')
    x = mf.mol.atom_coords()
    internal = _internal(x, np.ones(len(x)))
    obj = mf.copy()
    obj.chkfile = None
    with _origin(obj.mol):
        force = abs(_gradient(obj) @ internal.T @ internal).max()
        if force > tol:
            raise ValueError(f'optimize the geometry first (maximum force {force:.2g} Eh/bohr)')
        h, residual = _response_hessian(obj, xp)
    return dict(from_hessian(x, an._mass(mf.mol, mass), h), response_residual=residual)


def tensor(ff):
    """Compute the Wilson tensor from a full VPT2 or compact harmonic field.

    The returned axes (columns) span a,b,c for a nonlinear top and b,c
    for a linear one. The shape of dB is (mode,axis,axis) and tau is
    indexed by four axes. Linear tops also have the scalar DJ for l = 0.
    """
    x, mass = _geometry(ff.get('coords'), ff.get('mass'))
    w = _omega(ff)
    if np.any(w <= an.DEGENERATE):
        raise ValueError('use a minimum with all vibrations above 1 cm^-1')
    d = _directions(ff, x)
    m = mass*nist.AMU2AU
    r = x-m @ x/m.sum()
    rr = (m[:, None]*r).T @ r
    inertia = np.trace(rr)*np.eye(3)-rr
    moment, axes = np.linalg.eigh(inertia)
    linear = moment[0] < 1.e-6*moment[1]
    if len(w) != 3*len(x)-(5 if linear else 6):
        raise ValueError('ambiguous linear geometry')
    rotor = 'linear' if linear else 'nonlinear'
    if ff.get('rotor', rotor) != rotor:
        raise ValueError('rotor type inconsistent with the geometry')
    if 'axes' in ff:
        axes = _array(ff['axes'], 'axes', (3, 3)).copy()
        if (not np.allclose(axes.T @ axes, np.eye(3), atol=1.e-10, rtol=0)
                or not np.allclose(axes.T @ inertia @ axes, np.diag(moment),
                                   atol=1.e-10*moment[-1], rtol=0)):
            raise ValueError('expected orthonormal principal axes in order of increasing inertia')
    # Global inversion preserves every even-rank body tensor.
    if np.linalg.det(axes) < 0:
        axes = -axes
    if linear:
        axes, moment = axes[:, 1:], moment[1:]
        if np.linalg.norm(np.sqrt(m[:, None])*(r @ axes)) > 1.e-8*np.sqrt(moment[1]):
            raise ValueError('ambiguous near-linear rotor, supply a collinear equilibrium')
    b = .5/moment
    if 'rotational' in ff and not np.allclose(
            _array(ff['rotational'], 'rotational', b.shape), b, rtol=1.e-8, atol=0.):
        raise ValueError('rotational constants disagree with the geometry and masses')

    # Differentiate the full inverse inertia in the fixed Eckart frame.
    # Compute the trace in three Cartesian dimensions even for a line.
    trace = 2*np.einsum('a,ax,iax->i', m, r, d)
    mix = np.einsum('a,ax,iay->ixy', m, r @ axes, d @ axes)
    di = trace[:, None, None]*np.eye(len(b))-mix-mix.swapaxes(1, 2)
    db = -2*di*b[None, :, None]*b[None, None, :]
    if linear:
        # Identical transverse responses. Drop pure round-off in the
        # arbitrary transverse axes before forming the l=0 invariant.
        b[:] = b.mean()
        db = .5*np.trace(db, axis1=1, axis2=2)[:, None, None]*np.eye(2)
    # H04 = -sum_i (J . dB_i . J)^2/(2 omega_i), Eq. (87) of
    # Piccardo, Bloino and Barone (2015). tau is four times this coefficient.
    tau = -2*np.einsum('iab,icd,i->abcd', db, db, 1/w)
    result = dict(rotor=rotor, axes=axes, moments=moment, rotational=b,
                  omega=w.copy(), dB=db, tau=tau)
    if linear:
        result['DJ'] = -.25*tau[0, 0, 0, 0]
    return result


def _parameters(terms):
    b = _constants(terms.get('rotational'))
    if np.any(np.diff(b) > 0.):
        raise ValueError('expected principal constants in decreasing order')
    tau = _array(terms.get('tau'), 'tau', (len(b),)*4)
    tol = 1.e-11*abs(tau).max()
    if any(abs(tau-tau.transpose(p)).max() > tol
           for p in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1))):
        raise ValueError('expected the within-pair and pair-exchange symmetries of tau')
    if len(b) == 2:
        expected = tau[0, 0, 0, 0]*np.einsum('ij,kl->ijkl', np.eye(2), np.eye(2))
        if abs(tau-expected).max() > tol:
            raise ValueError('expected an isotropic transverse distortion tensor')
    return b, tau


def _angular(j):
    """Body-frame matrices a=z, b=x, c=y in increasing K_a order."""
    k = np.arange(-j, j+1, dtype=float)
    lower = np.diag(np.sqrt(j*(j+1)-k[:-1]*(k[:-1]+1)), 1)
    return np.array([np.diag(k), .5*(lower+lower.T), (lower-lower.T)/(2j)])


def _operators(b, tau, angular):
    n = angular.shape[-1]
    pair = (angular[:, None] @ angular[None, :]).reshape(9, n, n)
    rigid = np.einsum('a,aij->ij', b, pair[::4])
    quartic = np.einsum('ab,aik,bkj->ij', .25*tau.reshape(9, 9), pair, pair, optimize=True)
    return rigid, .5*(quartic+quartic.conj().T)


def block(terms, j):
    """Return the rigid H02 and quartic H04 matrices for one J and one M.

    Use low J. The quartic expansion is unbounded below at high rotation.
    Matrix order is K_a=-J,...,J. A linear l=0 block has dimension one.
    """
    if not isinstance(j, Integral) or isinstance(j, bool) or j < 0:
        raise ValueError('expected a nonnegative integer J')
    b, tau = _parameters(terms)
    if len(b) == 2:
        jj = j*(j+1)
        return np.array([[b.mean()*jj]]), np.array([[.25*tau[0, 0, 0, 0]*jj**2]])
    return _operators(b, tau, _angular(j))
