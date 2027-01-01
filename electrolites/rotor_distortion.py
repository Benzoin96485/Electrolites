"""Harmonic quartic centrifugal distortion in the equilibrium body frame.

All energies and distortion constants are in hartree. Angular momenta
are dimensionless. See docs/M3_ROTOR_DISTORTION.md for the conventions
and the low-J range of the expansion.
"""
from itertools import combinations_with_replacement, permutations
from numbers import Integral

import numpy as np
from pyscf.data import nist

from ._mgga_h1 import make_h1
from . import anharmonic as an
from ._harmonic_modes import _internal, _normal_modes
from ._nuclear_response import _nuclear, _origin
from ._polar_response import _orbitals
from ._population import host
from .vibrational_average import _array, _directions, _gradient, _omega
from .vibrational_rotor import _constants

__all__ = ['from_hessian', 'from_scf', 'tensor', 'block', 'watson']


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
    h1 = make_h1(driver, mf)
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
    For watson() results the second matrix includes the induced shift
    of the quadratic rotational terms in the same basis.
    """
    if not isinstance(j, Integral) or isinstance(j, bool) or j < 0:
        raise ValueError('expected a nonnegative integer J')
    j = int(j)
    if 'reduction' in terms:
        return _reduced_block(terms, j)
    b, tau = _parameters(terms)
    if len(b) == 2:
        jj = j*(j+1)
        return np.array([[b.mean()*jj]]), np.array([[.25*tau[0, 0, 0, 0]*jj**2]])
    return _operators(b, tau, _angular(j))


_REPRESENTATIONS = {'Ir': (1, 2, 0), 'IIr': (2, 0, 1), 'IIIr': (0, 1, 2)}
_QUARTICS = {'A': ('Delta_J', 'Delta_JK', 'Delta_K', 'delta_J', 'delta_K'),
             'S': ('D_J', 'D_JK', 'D_K', 'd1', 'd2')}


def _choice(reduction, representation):
    if not isinstance(reduction, str) or reduction not in _QUARTICS:
        raise ValueError("choose Watson reduction 'A' or 'S'")
    if not isinstance(representation, str) or representation not in _REPRESENTATIONS:
        raise ValueError("choose representation 'Ir', 'IIr' or 'IIIr'")
    return _QUARTICS[reduction], _REPRESENTATIONS[representation]


def _basis(angular, j, reduction, order):
    """Three quadratic shifts and the five operators of Eq. (92) or (93)."""
    x, y, z = angular[list(order)]
    z2 = z @ z
    jj = j*(j+1)
    p = x+1j*y
    p2 = p @ p
    ladder = p2+p2.conj().T
    ops = list(angular @ angular)
    ops.extend([-jj**2*np.eye(len(z)), -jj*z2, -z2 @ z2])
    if reduction == 'A':
        ops.extend([-jj*ladder, -.5*(z2 @ ladder+ladder @ z2)])
    else:
        p4 = p2 @ p2
        ops.extend([jj*ladder, p4+p4.conj().T])
    return np.array(ops)


def _generators(angular):
    """Three J components and ten Weyl-ordered cubic monomials in a,b,c."""
    ops = list(angular)
    for triple in combinations_with_replacement(range(3), 3):
        ops.append(sum(angular[a] @ angular[b] @ angular[c]
                       for a, b, c in permutations(triple))/6)
    return np.array(ops)


def _reduced_block(terms, j):
    reduction = terms['reduction']
    names, order = _choice(reduction, terms.get('representation'))
    b = _array(terms.get('rotational'), 'rotational', (3,))
    shift = _array(terms.get('shift'), 'shift', (3,))
    params = _array([terms['quartic'][k] for k in names], 'quartic', (5,))
    ops = _basis(_angular(j), j, reduction, order)
    return (np.einsum('a,aij->ij', b, ops[:3]),
            np.einsum('a,aij->ij', np.r_[shift, params], ops))


def watson(terms, reduction='A', *, representation='Ir'):
    """Reduce the equilibrium quartic operator for a resolved asymmetric top.

    Supply the result of tensor(), from_scf() or from_hessian(). The
    default is Watson A in I^r, (x,y,z)=(b,c,a). II^r and III^r place z
    along b and c respectively. All rotational vectors remain in a,b,c
    order. The quadratic shift and quartic constants are in hartree.

    Fit an exact first-order operator identity including all 13 contact
    generators, then check it on a separate angular momentum block.
    See docs/M3_WATSON.md for signs and conditioning limits.
    """
    names, order = _choice(reduction, representation)
    b, tau = _parameters(terms)
    threshold = np.sqrt(np.finfo(float).eps)
    if len(b) != 3 or np.min(-np.diff(b)) <= threshold*b.max():
        raise ValueError('Watson reduction requires a resolved asymmetric top')
    # Remove an identity in each J block before taking the commutator.
    # Scaling by the span puts the generator columns on an energy scale
    # comparable to the quartic columns. Undo that scaling after the solve.
    span = np.ptp(b)
    relative = (b-b[1])/span
    design, rhs = [], []
    for j in (1, 2):
        angular = _angular(j)
        rigid, quartic = _operators(relative, tau, angular)
        gen = _generators(angular)
        cols = np.concatenate([_basis(angular, j, reduction, order),
                               1j*(gen @ rigid-rigid @ gen)])
        design.append(cols.reshape(len(cols), -1).T)
        rhs.append(quartic.ravel())
    design, rhs = np.vstack(design), np.concatenate(rhs)
    design = np.vstack([design.real, design.imag])
    rhs = np.r_[rhs.real, rhs.imag]
    norm = np.linalg.norm(design, axis=0)
    if not np.all(norm):
        raise ValueError('singular Watson reduction for this representation')
    coeff, _, rank, s = np.linalg.lstsq(design/norm, rhs, rcond=None)
    if rank != len(norm) or s[-1] <= threshold*s[0]:
        raise ValueError('ill-conditioned Watson reduction for this representation')
    coeff /= norm
    shift = coeff[:3]
    result = dict(reduction=reduction, representation=representation,
                  rotational=b.copy(), shift=shift, effective=b+shift,
                  quartic=dict(zip(names, coeff[3:8], strict=True)),
                  generator=coeff[8:]/span, condition=s[0]/s[-1])
    # Hold out J=3. At this order H04 = H04(red) + i[G,H02].
    angular = _angular(3)
    rigid, quartic = _operators(relative, tau, angular)
    gen = np.einsum('a,aij->ij', coeff[8:], _generators(angular))
    reduced = _reduced_block(result, 3)[1]
    err = np.linalg.norm(quartic-reduced-1j*(gen @ rigid-rigid @ gen))
    result['residual'] = err/max(np.linalg.norm(quartic), np.finfo(float).tiny)
    if not np.isfinite(result['residual']) or result['residual'] > threshold:
        raise ValueError('unstable Watson operator reduction')
    return result
