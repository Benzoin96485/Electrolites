"""Angular velocity response of a rigid closed-shell Dirac–Coulomb molecule."""
from dataclasses import dataclass

import numpy as np

from . import magnetizability as mg, spinor_doublet as sd, spinor_magnetic_response as mr
from . import spinor_response as sr, x2c_coulomb as fixed, x2c_spinor as sp
from ._sf_dhf import adjoint, blocks
from ._spinor_second import _basis

__all__ = ['kernel', 'Tensor', 'Result']


@dataclass(frozen=True)
class Tensor:
    """Nuclear and electronic parts in the same units as total.

    The sign of an energy branch labels the virtual slot of the excited
    density coupled to the magnetic probe. Both branches share one solve.
    """
    nuclear: object
    positive_orbital: object
    positive_spin: object
    negative_orbital: object
    negative_spin: object

    @property
    def orbital(self):
        return self.positive_orbital+self.negative_orbital

    @property
    def spin(self):
        return self.positive_spin+self.negative_spin

    @property
    def electronic(self):
        return self.orbital+self.spin

    @property
    def total(self):
        return self.nuclear+self.electronic

    @property
    def isotropic(self):
        """Trace over three axes divided by three, also for a linear rotor."""
        return self.total.trace(axis1=-2, axis2=-1)/3


@dataclass(frozen=True)
class Result:
    """First index is the field or nuclear spin, last is rotor angular momentum."""
    spin_rotation: Tensor
    rotational_g: Tensor
    atoms: tuple
    zeta: tuple
    isotopes: tuple
    g_factors: np.ndarray
    mass: np.ndarray
    center: np.ndarray
    inverse_inertia: np.ndarray
    rotational_constants: np.ndarray
    speed: float
    negative: bool
    rkb_density: object
    residual: float
    nullity: int
    stationarity: float
    symmetry_error: float
    reciprocity_error: float


def _angular(sys, center):
    """L and S in the unscaled RKB basis, with small functions (sigma.p) chi."""
    m, xp = sys.mol, sys.xp
    aux, t = _basis(m)
    sigma = xp.asarray(sd._SIGMA)
    with m.with_common_orig(center):
        ll = -1j*xp.asarray(m.intor_asymmetric('int1e_cg_irxp', comp=3))
    with aux.with_common_orig(center):
        dl = -1j*xp.asarray(aux.intor_asymmetric('int1e_cg_irxp', comp=3))
    ds = xp.asarray(aux.intor_symmetric('int1e_ovlp'))
    # The -i of each momentum cancels between bra and ket.
    p = xp.einsum('ast,aip->spti', sigma, xp.asarray(t)).reshape(2, aux.nao, sys.m)
    lss = sum(adjoint(b) @ dl @ b for b in p)
    spin = .5*sigma
    ss = sum(adjoint(b) @ (ds @ xp.einsum('at,tpi->api', spin[:, s], p))
             for s, b in enumerate(p))
    zero = xp.zeros_like(ss)
    orbital = blocks(sp._spin_free(xp, ll), zero, lss)
    angular_spin = blocks(xp.kron(spin, xp.asarray(m.intor_symmetric('int1e_ovlp'))), zero, ss)
    return orbital, angular_spin


def _rigid(mol, center, atoms):
    """Magnetic coupling to classical currents at unit angular speed."""
    z = mol.atom_charges()
    x = mol.atom_coords()-center

    def tensor(d, w):
        dyad = (x.T*w) @ d
        return dyad.trace()*np.eye(3)-dyad

    nuclear = np.empty((len(atoms), 3, 3))
    for j, k in enumerate(atoms):
        d = x-x[k]
        r = np.linalg.norm(d, axis=1)
        r[k] = np.inf
        nuclear[j] = tensor(d, z/r**3)
    return tensor(x, z), nuclear


def kernel(state, atoms=None, *, mass=None, g_factors=None, magnetization='charge',
           negative=True, density=False, max_memory=None):
    """Return equilibrium spin-rotation C (kHz) and dimensionless rotational g.

    The Hamiltonian is I.C.J - B.g.J/(2 m_p), where J is the angular
    momentum of the rotor. Use the center of mass for both rotation
    and the fixed uniform-field gauge. Supply one mass in u per atom
    and optional nuclear g factors or Isotope objects by symbol or site.
    The default uses common isotope masses and the NMR isotopes of
    magnetizability.spin_rotation. These choices are independent.

    Use atoms=() for rotational g alone. The optional density is the
    derivative with respect to angular velocity in atomic units. A
    negative=False calculation restricts the solve to electronic
    rotations, which changes the coupled positive amplitudes as well.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    if not state.paired:
        raise NotImplementedError('use a paired closed-shell Dirac-Coulomb reference')
    if np.any(sys.field) or np.any(sys.qfield):
        raise NotImplementedError('a rigid rotor requires zero applied electric fields')
    negative = fixed._boolean(negative, 'negative')
    density = fixed._boolean(density, 'density')
    atoms, zeta = mr._nuclei(sys, atoms, magnetization)
    mol, xp = sys.mol, sys.xp
    if mol._bas[:, 1].max() >= 15:
        raise NotImplementedError('angular momentum too high for the derivative basis')
    isotopes, g = mg._g_factors(mol, atoms, g_factors)
    mass, center, inverse, constants = mg._inertia(mol, mass)
    count = 9+3*len(atoms)
    dim = 2*((1+negative)*sys.m-sys.nelec)*sys.nelec
    out = 16*((240+10*count)*sys.m**2+10*count*dim+2*count**2)
    rot, stat, h, sym = sr._jacobian(state, negative, max_memory, out)
    op = mr._vertices(sys, atoms, zeta, center)
    probe = sr._source(rot, op)
    del op
    ql, qs = [sr._source(rot, sys.ao.T @ a @ sys.ao) for a in _angular(sys, center)]
    q = xp.concatenate((ql, qs, probe), axis=1)
    w, residual, nullity = sr._solve(h, 0., -q)
    # Differentiating in the opposite order measures J in a magnetic field.
    reverse = -2.*(w[:, 6:].T @ (ql+qs))
    cut = 2*sys.nelec*rot.negative
    parts = [-2.*(probe[sl].T @ w[sl, col]) for sl in (slice(cut, None), slice(None, cut))
             for col in (slice(3), slice(3, 6))]
    error = float(xp.max(abs(sum(parts)-reverse)))
    if not error < 1.e-9*max(1., float(xp.max(abs(reverse)))):
        raise ArithmeticError('inconsistent magnetic and angular response orders')
    b, n = _rigid(mol, center, atoms)
    inv = xp.asarray(inverse)
    mp = mg.PROTON_MASS
    scale = xp.asarray(g)[:, None, None]*(mg.AU2KHZ/(2*mp))
    rotation = Tensor(mp*xp.asarray(b) @ inv, *(-2*mp*a[:3] @ inv for a in parts))
    spin = Tensor(-scale*(xp.asarray(n) @ inv)/sys.c**2,
                  *(scale*(a[3:].reshape(len(atoms), 3, 3) @ inv) for a in parts))
    dm = None
    if density:
        # The co-rotating Hamiltonian contains -omega.(L+S).
        if dim:
            dm = sys.ao @ sr._density(rot, -w[:, :3]-w[:, 3:6]) @ sys.ao.T
        else:
            dm = xp.zeros((3, 2*sys.m, 2*sys.m), dtype=xp.complex128)
    return Result(spin, rotation, atoms, zeta, tuple(isotopes), g, mass, center, inverse,
                  constants, sys.c, negative, dm, residual, nullity, stat, sym, error)
