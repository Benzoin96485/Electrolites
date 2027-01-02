"""Analytic density and charge derivatives for fixed and moving planes (J01/I13)."""
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
from pyscf import gto

from . import eda_displacement as cd
from ._population import array_module, host, real_array
from ._spinor_second import _basis
from .isc.somf_gpu import cart_mol

__all__ = ['project', 'kernel', 'spinor', 'Motion', 'SpinorMotion', 'Slabs']


@dataclass(frozen=True)
class Motion:
    """Ground profile and directional derivatives with a leading mode index.

    The origin and axis of the derivative profile specify the reference
    frame. Their derivatives are stored separately. `dipole`, when present,
    is the derivative of the total dipole along the moving normal.
    """
    reference: cd.Profile
    derivative: cd.Profile
    directions: np.ndarray
    axis_derivative: np.ndarray
    origin_derivative: np.ndarray
    distance_derivative: np.ndarray
    dipole: np.ndarray | None = None
    residual: float | None = None

    def polarize(self, polarization=None, *, derivative=None):
        """Contract a full spatial Raman or hyper-Raman profile after projection.

        With no arguments, follow the moving unit normal for every incident
        field. An explicit laboratory polarization is fixed unless its
        derivative is supplied, one row per nuclear direction. Complex
        vectors are contracted without conjugation or normalization.
        """
        return _polarize(self, polarization, derivative)

    def slabs(self, cuts=None):
        """Resolve the electronic dipole derivative between sampled planes.

        Distances must be increasing. By default return each adjacent interval.
        Supply increasing interior plane indices to group cells into slabs.
        The two outer planes always delimit the result. An empty list gives
        one slab. The integrated result excludes ionic contributions.
        """
        return _slabs(self, cuts)


@dataclass(frozen=True)
class Slabs:
    """Finite-interval electronic moments with a trailing slab index.

    The amplitude is the derivative of the negative first moment, including
    moving boundaries. Its leading axis indexes nuclear displacements. The
    defect is the full electronic derivative minus the integrated sum.
    """

    boundaries: np.ndarray
    boundary_derivative: np.ndarray
    population: np.ndarray
    population_derivative: np.ndarray
    reference: np.ndarray
    amplitude: np.ndarray
    defect: np.ndarray

    @property
    def total(self):
        return self.amplitude.sum(axis=-1)

    @property
    def strength(self):
        """Squared modulus of the coherent sum over the sampled range."""
        return np.abs(self.total)**2

    @property
    def shares(self):
        """Signed contributions with half of each cross term per participant."""
        return (self.amplitude*self.total.conj()[..., None]).real

    def interference(self, i, j):
        """Full cross term between distinct slabs, without a dense pair array."""
        for k in (i, j):
            if (isinstance(k, bool) or not isinstance(k, Integral)
                    or not 0 <= k < self.amplitude.shape[-1]):
                raise ValueError('expected an in-range slab index')
        if i == j:
            raise ValueError('choose two distinct slabs')
        return 2*(self.amplitude[..., i]*self.amplitude[..., j].conj()).real


def _slabs(line, cuts):
    a, b = line.reference, line.derivative
    z = np.asarray(a.distances)
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or not np.all(np.diff(z) > 0.):
        raise ValueError('expected at least two strictly increasing plane distances')
    if cuts is None:
        idx = np.arange(len(z))
    else:
        c = host(cuts)
        if (c.ndim != 1 or (c.size and (c.dtype.kind not in 'iu' or np.any(c < 1)
                or np.any(c >= len(z)-1) or np.any(c[1:] <= c[:-1])))):
            raise ValueError('cuts must be increasing interior plane indices')
        idx = np.concatenate(([0], c.astype(np.intp), [len(z)-1]))

    # Cubic Hermite integration of Q with Q_z = rho. Combine the surface
    # term -[z Q] with the trapezoid before summing, so a constant tail of
    # Q cancels exactly. Endpoint derivatives already follow each plane.
    dz = line.distance_derivative
    h = np.diff(z)
    center = .5*(z[1:]+z[:-1])
    velocity = dz.reshape((len(dz),)+(1,)*(a.charge.ndim-1)+(len(z),))
    dc = .5*(velocity[..., 1:]+velocity[..., :-1])
    dh = np.diff(velocity)
    dq, dr = np.diff(a.charge), np.diff(a.density)
    moment = -center*dq-h*h*dr/12
    derivative = (-center*np.diff(b.charge)-dc*dq
                  -h*h*np.diff(b.density)/12-h*dh*dr/6)
    ref = np.add.reduceat(moment, idx[:-1], axis=-1)
    amp = np.add.reduceat(derivative, idx[:-1], axis=-1)
    return Slabs(z[idx], dz[:, idx], np.diff(a.charge[..., idx]), np.diff(b.charge[..., idx]),
                 ref, amp, -b.first_moment-amp.sum(axis=-1))


def _polarize(line, polarization, derivative):
    n = len(line.directions)
    shape = np.shape(line.reference.electrons)
    if shape not in ((3,), (3, 3)):
        raise ValueError('expected uncontracted Raman or hyper-Raman field axes')
    if polarization is None:
        if derivative is not None:
            raise ValueError('a custom derivative requires a polarization')
        e, de = line.reference.axis, line.axis_derivative
    else:
        e = host(polarization)
        if (e.shape != (3,) or e.dtype.kind not in 'iufc' or not np.isfinite(e).all()
                or not np.any(e)):
            raise ValueError('polarization must be a finite nonzero vector')
        de = np.zeros((n, 3)) if derivative is None else host(derivative)
        if de.shape == (3,) and n == 1:
            de = de[None]
        if de.shape != (n, 3) or de.dtype.kind not in 'iufc' or not np.isfinite(de).all():
            raise ValueError('expected a finite polarization derivative per direction')

    ref, rate = [], []
    for name in ('charge', 'density', 'electrons', 'first_moment'):
        a = getattr(line.reference, name)
        b = getattr(line.derivative, name)
        if len(shape) == 1:
            value = np.einsum('a...,a->...', a, e)
            change = np.einsum('na...,a->n...', b, e)+np.einsum('a...,na->n...', a, de)
        else:
            value = np.einsum('ab...,a,b->...', a, e, e)
            # Each incident leg changes, even for a symmetric field tensor.
            change = (np.einsum('nab...,a,b->n...', b, e, e)
                      +np.einsum('ab...,na,b->n...', a, de, e)
                      +np.einsum('ab...,a,nb->n...', a, e, de))
        ref.append(value)
        rate.append(change)

    base = line.reference
    p = cd.Profile(base.distances, base.axis, base.origin, *ref)
    q = cd.Profile(base.distances, base.axis, base.origin, *rate)
    return replace(line, reference=p, derivative=q, dipole=-q.first_moment)


@dataclass(frozen=True)
class SpinorMotion:
    """The two electron components and the derivative of their sum."""
    total: Motion
    large: Motion
    small: Motion
    defect: np.ndarray


def _modes(mol, value):
    if value is None:
        return np.eye(3*mol.natm).reshape(-1, mol.natm, 3)
    v = host(value)
    if v.ndim == 2:
        v = v[None]
    if (v.ndim != 3 or v.shape[1:] != (mol.natm, 3) or v.dtype.kind not in 'iuf'
            or not len(v) or not np.isfinite(v).all()):
        raise ValueError('directions must be finite (natm, 3) or (n, natm, 3) displacements')
    return v.astype(float, copy=False)


def _velocity(value, n, name):
    if value is None:
        return np.zeros((n, 3))
    v = host(value)
    if v.shape == (3,) and n == 1:
        v = v[None]
    if v.shape != (n, 3) or v.dtype.kind not in 'iuf' or not np.isfinite(v).all():
        raise ValueError(f'{name} must give one finite vector per direction')
    return v.astype(float, copy=False)


def _frame(mol, directions, bond, origin, axis, origin_derivative, axis_derivative, fractional):
    if not isinstance(fractional, (bool, np.bool_)) or (fractional and bond is None):
        raise ValueError('fractional=True requires a bond and the flag must be boolean')
    if bond is not None:
        if any(v is not None for v in (origin, axis, origin_derivative, axis_derivative)):
            raise ValueError('choose either a bond or an explicit frame')
        if (not isinstance(bond, (list, tuple, np.ndarray)) or np.ndim(bond) != 1
                or len(bond) != 2 or any(not isinstance(i, Integral) or isinstance(i, bool)
                                         or not 0 <= i < mol.natm for i in bond)):
            raise ValueError('expected two atom indices for the bond')
        a, b = bond
        origin = mol.atom_coord(a)
        axis = mol.atom_coord(b)-origin
        origin_derivative = directions[:, a]
        axis_derivative = directions[:, b]-origin_derivative
    o = np.zeros(3) if origin is None else cd._vector(origin, 'origin')
    v = np.array([0., 0., 1.]) if axis is None else cd._vector(axis, 'axis')
    norm = np.linalg.norm(v)
    if not 0. < norm < np.inf:
        raise ValueError('zero or invalid axis')
    normal = v/norm
    do = _velocity(origin_derivative, len(directions), 'origin_derivative')
    dv = _velocity(axis_derivative, len(directions), 'axis_derivative')
    dn = (dv - (dv @ normal)[:, None]*normal)/norm
    return o, normal, do, dn, (norm, dv @ normal) if fractional else None


def _generators(mol):
    """Infinitesimal rotations of Cartesian monomials, separate from center motion."""
    loc = mol.ao_loc_nr()
    out = np.zeros((3, mol.nao, mol.nao))
    shells = {}
    for i in range(mol.nbas):
        angular = mol.bas_angular(i)
        if angular == 0:
            continue
        if angular not in shells:
            powers = [tuple(v) for v in cd._powers(angular)]
            index = {a: j for j, a in enumerate(powers)}
            block = np.zeros((3, len(index), len(index)))
            for j, p in enumerate(powers):
                for k in range(3):
                    # (e_k cross r) dot grad = r_a d_b - r_b d_a.
                    a, b = (k+1) % 3, (k+2) % 3
                    for x, y, sign in ((a, b, 1.), (b, a, -1.)):
                        if p[y]:
                            q = list(p)
                            q[y] -= 1
                            q[x] += 1
                            block[k, index[tuple(q)], j] += sign*p[y]
            shells[angular] = block
        block = shells[angular]
        width = block.shape[1]
        for j in range(loc[i], loc[i+1], width):
            out[:, j:j+width, j:j+width] = block
    return out


def _join(profiles):
    first = profiles[0]
    return cd.Profile(first.distances, first.axis, first.origin,
                      *(np.concatenate([getattr(p, name) for p in profiles]) for name in
                        ('charge', 'density', 'electrons', 'first_moment')))


def _motion(mol, dm, ddm, distances, directions, frame, block_size, *, nuclei=False,
            residual=None, plane_velocity=None):
    xp = array_module(dm)
    n, nao = len(directions), mol.nao
    o, normal, do, dn, stretch = frame
    kw = dict(axis=normal, origin=o, block_size=block_size)
    if dm.shape != (nao, nao) or ddm.shape != (n, nao, nao):
        raise ValueError('expected one AO density and one density derivative per direction')
    if plane_velocity is not None:
        ref, slope = cd._project(mol, dm, distances, slope=True, **kw)
        dz = np.asarray(plane_velocity)
        if (stretch is not None or dz.shape != (n, len(ref.distances))
                or dz.dtype.kind not in 'iuf' or not np.isfinite(dz).all()):
            raise ValueError('invalid plane motion')
    elif stretch is None:
        ref = cd.project(mol, dm, distances, **kw)
        dz = np.zeros((n, len(ref.distances)))
    else:
        length, speed = stretch
        fractions = host(distances)
        if fractions.ndim != 1 or fractions.dtype.kind not in 'fiu':
            raise ValueError('expected a vector of real bond fractions')
        distances = fractions*length
        dz = speed[:, None]*fractions
        ref, slope = cd._project(mol, dm, distances, slope=True, **kw)
    if not bool(xp.allclose(ddm, ddm.swapaxes(1, 2), rtol=0., atol=1.e-10)):
        raise ValueError('expected symmetric density derivatives')
    # Pull the calculation back to the reference plane by an infinitesimal
    # rigid transformation. This preserves the volume and surface measures.
    omega = np.cross(normal, dn)
    r = mol.atom_coords()-o
    relative = do[:, None]+np.cross(omega[:, None], r)-directions
    cart = cart_mol(mol)
    nc = cart.nao
    c = xp.eye(nc) if mol.cart else xp.asarray(mol.cart2sph_coeff())
    aux, derivative = _basis(mol)
    both = gto.conc_mol(cart, aux)
    if not both.cart or both.nao != nc+aux.nao:
        raise RuntimeError('unexpected derivative basis layout')
    atom = np.repeat(mol._bas[:, gto.ATOM_OF], np.diff(mol.ao_loc_nr()))
    t = xp.asarray(derivative)
    rotated = xp.asarray(_generators(cart)) @ c if np.any(omega) else None
    first = dm @ c.T
    batches = []
    for i in range(0, n, 4):
        part = slice(i, i+4)
        change = c @ ddm[part] @ c.T
        if rotated is not None:
            dc = xp.tensordot(xp.asarray(omega[part]), rotated, axes=1)
            extra = dc @ first
            change += extra+extra.swapaxes(1, 2)
        velocity = xp.asarray(relative[part][:, atom, :])
        d = xp.einsum('bia,aip->bpi', velocity, t) @ first
        extended = xp.zeros((len(d), both.nao, both.nao))
        extended[:, :nc, :nc] = change
        extended[:, nc:, :nc] = d
        extended[:, :nc, nc:] = d.swapaxes(1, 2)
        batches.append(cd.project(both, extended, distances, **kw))
    result = _join(batches)
    if stretch is not None or plane_velocity is not None:
        # Only the sampled boundaries move along the normal. The physical
        # coordinate of the first moment is still in bohr.
        result = cd.Profile(result.distances, normal, o, result.charge+dz*ref.density,
                            result.density+dz*slope, result.electrons, result.first_moment)
    dipole = None
    if nuclei:
        ionic = (directions-do[:, None]) @ normal + dn @ r.T
        dipole = ionic @ mol.atom_charges()-result.first_moment
    return Motion(ref, result, directions, dn, do, dz, dipole, residual)


def project(mol, dm, distances, directions=None, *, dm1=None, bond=None, fractional=False, axis=None,
            origin=None, axis_derivative=None, origin_derivative=None, block_size=1024):
    """Differentiate a supplied real AO density in a moving Gaussian basis.

    The optional `dm1` contains matrix derivatives, excluding motion of the
    basis functions. If absent the AO matrix is held fixed. Directions are
    in bohr per unit of the perturbation and remain unnormalized. Omit them
    for the full atom-major Cartesian basis. `bond=(a,b)` selects atom a as
    origin and the instantaneous a-to-b axis. For a custom frame supply
    derivatives of the raw axis and origin, one row per direction. Plane
    distances are held fixed in bohr in the indicated frame. With a bond,
    set `fractional=True` to supply fractions of the instantaneous bond
    length. The returned distances, derivatives and moments use bohr.
    """
    v = _modes(mol, directions)
    frame = _frame(mol, v, bond, origin, axis, origin_derivative, axis_derivative, fractional)
    xp = array_module(dm)
    dm = real_array(xp, dm, 'density')
    if dm1 is None:
        ddm = xp.broadcast_to(xp.zeros((mol.nao, mol.nao)), (len(v), mol.nao, mol.nao))
    else:
        ddm = real_array(xp, dm1, 'density derivatives')
        if ddm.ndim == 2:
            ddm = ddm[None]
    return _motion(mol, dm, ddm, distances, v, frame, block_size)


def _core_gradient(mf):
    """Build a local host gradient consistent with contracted ECP energies."""
    grad = mf.nuc_grad_method()
    if len(mf.mol._ecpbas):
        from pyscf import lib

        from ._scalar_ecp import ScalarECPGrad

        if not isinstance(grad, ScalarECPGrad):
            lib.set_class(grad, (ScalarECPGrad, type(grad)))
    return grad


def _grid_labels(obj):
    """Rebuild Becke weights with the element labels used to make the grid."""
    from pyscf import gto

    mol = obj.grids.mol
    charges = [gto.charge(x) for x in mol.elements]
    if not np.array_equal(charges, mol.atom_charges()):
        # Both an ECP site and a fragment ghost can retain their real element
        # label. Only the grid response needs these radii, never the core.
        obj.grids = obj.grids.copy()
        obj.grids.mol = mol.copy()
        obj.grids.mol._atm[:, gto.CHARGE_OF] = charges


def _single(mf, xp, directions, weight):
    """Differentiate the core eigenproblem, including the occupied metric term."""
    from pyscf import scf

    from ._polar_response import _orbitals

    mol = mf.mol
    co, cv, gaps, _, _ = _orbitals(mf, xp, one_electron=True)
    k = next(i for i, c in enumerate(co) if c.shape[1])
    o, v, gap = co[k], cv[k], gaps[k]
    if not bool(xp.all(xp.isfinite(gap) & (gap > 0.))):
        raise ValueError('positive core gap required for one-electron response')
    h = xp.asarray(mf.get_hcore())
    e = o.T @ (h if h.ndim == 2 else h[k]) @ o
    ds = -xp.asarray(mol.intor('int1e_ipovlp', comp=3))
    h1 = _core_gradient(scf.RHF(mol)).hcore_generator(mol)
    dc = xp.zeros((len(directions), mol.nao, 1))
    for atom, (p, q) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        if not directions[:, atom].any():
            continue
        left = xp.zeros_like(ds)
        left[:, p:q] = ds[:, p:q]
        so = (left+left.swapaxes(1, 2)) @ o
        change = -.5*(o @ (o.T @ so))
        change -= v @ ((v.T @ (xp.asarray(h1(atom)) @ o-so*e))/gap)
        dc += xp.tensordot(xp.asarray(directions[:, atom]), change, axes=1)
    left = weight*(dc @ o.T)
    return left+left.swapaxes(1, 2)


def kernel(mf, distances, directions=None, *, bond=None, fractional=False, axis=None, origin=None,
           axis_derivative=None, origin_derivative=None, channel='total', grid_response=True,
           tol=1.e-10, max_cycle=100, block_size=1024):
    """Relax the SCF orbitals and project a nuclear displacement onto planes.

    Input displacements and the frame are as in `project`. Channel choices
    are total, alpha, beta or spin (alpha minus beta). Only the total gives
    a projected electric dipole derivative including point charges. The
    optional PCM response describes the polarization of the solute. It
    does not add surface charges to the electron profile. In vacuum, scalar
    ECPs give valence profiles with effective ionic charges. Fitted
    references retain their choice of RI-J or RI-JK derivatives.
    """
    mol = mf.mol
    v = _modes(mol, directions)
    frame = _frame(mol, v, bond, origin, axis, origin_derivative, axis_derivative, fractional)
    initial, ddm, residual = _matrices(mf, v, channel, grid_response, tol, max_cycle)
    return _motion(mol, initial, ddm, distances, v, frame, block_size,
                   nuclei=channel == 'total', residual=residual)


def _matrices(mf, v, channel, grid_response, tol, max_cycle, *, separate=False):
    """SCF density and AO response, optionally retaining both spins in one solve."""
    from pyscf.gto.mole import NUC_ECP, NUC_MOD_OF, NUC_POINT

    from . import _efg_hfc_grad as nuclear
    from ._hf1e import core_only
    from ._nuclear_response import _origin
    from ._polar_response import _one_electron

    pcm = getattr(mf, 'with_solvent', None)
    if pcm is not None and (type(pcm).__name__ != 'PCM' or not hasattr(mf, 'undo_solvent')):
        raise NotImplementedError('only equilibrium PCM solvent derivatives are supported')
    bare = mf if pcm is None else mf.undo_solvent()
    rij = getattr(bare, 'only_dfj', False)
    if rij and getattr(bare, 'with_df', None) is None:
        raise NotImplementedError('RI-J requires a fitted SCF reference')
    # Direct J/K and RI-JK cancel for a single electron. Ordinary UHF
    # with RI-J retains a residual J-K. Only HF1e always solves Hcore.
    single = pcm is None and _one_electron(bare) and (not rij or core_only(bare))
    xp = nuclear._reference(bare, tol, max_cycle, allow_single=single, allow_ecp=True)
    mol = mf.mol
    if mol.has_ecp_soc() or (pcm is not None and mol.has_ecp()):
        raise NotImplementedError('ECP displacement requires a scalar potential in vacuum')
    if (hasattr(mf, 'field_components')
            or not np.isin(mol._atm[:, NUC_MOD_OF], (NUC_POINT, NUC_ECP)).all()):
        raise NotImplementedError('requires point nuclei or scalar ECPs and no applied field')
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    if kind not in ('HF', 'LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('unsupported exchange-correlation functional')
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    if channel not in ('total', 'alpha', 'beta', 'spin'):
        raise ValueError('unknown electron channel')
    axes, weights = nuclear._directions(v, mol.natm)
    obj = mf.copy() if pcm is None else nuclear._equilibrium_pcm(mf, bare, xp)
    obj.chkfile = None
    if getattr(obj, 'with_df', None) is not None:
        from ._rij_hessian import copy_fit
        copy_fit(obj, xp)
    dm = xp.asarray(obj.make_rdm1()).reshape(-1, mol.nao, mol.nao)
    factors = ({'total': (1.,), 'alpha': (.5,), 'beta': (.5,), 'spin': (0.,)}
               if len(dm) == 1 else
               {'total': (1., 1.), 'alpha': (1., 0.), 'beta': (0., 1.), 'spin': (1., -1.)})
    if separate and channel != 'total':
        raise ValueError('separate spin blocks require the total density')
    w = factors[channel]
    if single:
        sign = 1. if mol.spin > 0 else -1.
        factor = {'total': 1., 'spin': sign, 'alpha': .5*(1+sign), 'beta': .5*(1-sign)}[channel]
        initial = factor*dm.sum(axis=0)
    else:
        initial = sum(d*weight for d, weight in zip(dm, w, strict=True))
    split = separate and not single and len(dm) == 2
    if split:
        initial = dm
    shape = (len(v), mol.nao, mol.nao)
    ddm = xp.zeros((2, *shape) if split else shape)
    residual = 0.
    if single:
        if mol.natm > 1 and len(axes) and factor:
            with _origin(mol):
                ddm = _single(obj, xp, v, factor)
    elif mol.natm > 1 and len(axes) and any(w):
        moving = bool(grid_response and kind != 'HF')
        if xp is np:
            if len(mol._ecpbas):
                # make_h1 requests the core derivative via the copied SCF.
                obj.nuc_grad_method = lambda: _core_gradient(bare)
            if moving:
                _grid_labels(obj)
        with _origin(mol):
            orbitals, coeff, mo1, residual = nuclear._response(
                obj, xp, host(dm), kind, moving, tol, max_cycle, axes)
        co, _, _, _, factor = orbitals
        left = xp.zeros((len(axes), 2 if split else 1, mol.nao, mol.nao))
        for i, (weight, occupied, c, change) in enumerate(zip(w, co, coeff, mo1, strict=True)):
            if weight and occupied.shape[1]:
                dc = change if xp is np else c @ change
                left[:, i if split else 0] += (weight*factor)*(dc @ occupied.T)
        full = xp.tensordot(xp.asarray(weights), left+left.swapaxes(-1, -2), axes=1)
        ddm = full.swapaxes(0, 1) if split else full[:, 0]
    if separate and not split:
        if single:
            spins = (1., 0.) if mol.spin > 0 else (0., 1.)
            initial, ddm = (xp.stack([s*x for s in spins]) for x in (initial, ddm))
        else:
            initial, ddm = (xp.broadcast_to(.5*x, (2, *x.shape)) for x in (initial, ddm))
    return initial, ddm, residual


def spinor(state, distances, directions=None, *, bond=None, fractional=False, axis=None, origin=None,
           axis_derivative=None, origin_derivative=None, block_size=1024, max_memory=None):
    """Differentiate the full unscaled RKB electron density, including both bases.

    The projected dipole in the moving frame includes the derivative of
    its direction and, for charged molecules, its origin. `defect` compares
    it with the independent atomic polar tensor plus those frame terms.
    """
    from . import spinor_displacement as sd
    from . import spinor_hessian as sh
    from . import spinor_multipole as sm

    base_origin = sm._origin(state, origin)
    if bond is None:
        origin = base_origin
    mol, sys = state.mol, state._system
    v = _modes(mol, directions)
    frame = _frame(mol, v, bond, origin, axis, origin_derivative, axis_derivative, fractional)
    o, normal, do, dn, _ = frame
    r = sh.response(state, directions=v, max_memory=max_memory)
    n, m = sys.n, sys.m
    aux, spin = sm._momentum(sys, mol)

    def large(d):
        return (d[..., :n, :n]+d[..., n:m, n:m]).real

    def small(d):
        return sum(((a @ d[..., m:, m:]) @ a.conj().T).real for a in spin)

    def symmetric(d):
        return .5*(d+d.swapaxes(-1, -2))

    d0, d1 = state.rkb_density, r.rkb_density
    a = _motion(mol, symmetric(large(d0)), symmetric(large(d1)), distances,
                v, frame, block_size)
    b = _motion(aux, symmetric(small(d0)), symmetric(small(d1)), distances,
                v, frame, block_size)
    values = sd._join(a.reference, b.reference)
    rate = sd._join(a.derivative, b.derivative)
    ionic = (v-do[:, None]) @ normal + dn @ (mol.atom_coords()-o).T
    dipole = ionic @ mol.atom_charges()-rate.first_moment
    total = Motion(values, rate, v, dn, do, a.distance_derivative, dipole, r.residual)
    expected = r.dipole @ normal + dn @ state.dipole(o)-mol.charge*(do @ normal)
    return SpinorMotion(total, a, b, dipole-expected)
