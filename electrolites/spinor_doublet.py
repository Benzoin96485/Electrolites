"""Magnetic observables in a Dirac-Coulomb determinant and its time reverse.

The two-state subspace defines a pseudospin one half. Both solvers
support London orbitals and restricted magnetic balance. Origins are
in bohr. Use the Dirac electron magnetic moment, omitting the anomalous
moment, Gaunt, Breit and other QED terms.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist

from . import magnetic_pc, nuclear_isotopes, x2c_spinor
from ._population import array_module, host
from ._sf_dhf import adjoint, blocks
from ._spinor_eri import matrix, quaternion
from .x2c_coulomb import _vector

__all__ = ['project', 'one_electron', 'Doublet', 'Hyperfine']

_SIGMA = -1j*quaternion(np)[1:]


def _partner(c):
    """Spin-1/2 time reversal, with Theta^2 = -1 for one spinor."""
    xp = array_module(c)
    a, b, u, v = xp.split(c.conj(), 4)
    return xp.concatenate((-b, a, -v, u))


def _adjugate(a):
    """Adjugate without division by singular values, including a 1 by 1 zero."""
    xp = array_module(a)
    u, s, vh = xp.linalg.svd(a)
    left = xp.concatenate((xp.ones(1), xp.cumprod(s[:-1])))
    right = xp.concatenate((xp.cumprod(s[:0:-1])[::-1], xp.ones(1)))
    inv = (adjoint(vh)*(left*right)) @ adjoint(u)
    return xp.linalg.det(u@vh)*inv, s


def _densities(c, metric):
    """D[a,b] satisfies Tr(O D[a,b]) = <Phi_a|O|Phi_b>."""
    xp = array_module(c)
    n = c.shape[1]
    if not n % 2:
        raise ValueError('an odd electron count is required for a Kramers doublet')
    if float(xp.max(abs(adjoint(c)@metric@c-xp.eye(n)))) > 1.e-8:
        raise ValueError('spinors are not orthonormal in the RKB metric')
    b = _partner(c)
    p = adjoint(c)@metric@b
    error = float(xp.max(abs(p+p.T)))
    if not error < 1.e-9:
        raise ArithmeticError('time-reversed overlap is not skew symmetric')
    # For odd N the overlap vanishes. Its first cofactors need not vanish.
    # In particular, for one electron the empty minor equals one.
    adj, s = _adjugate(.5*(p-p.T))
    d = xp.empty((2, 2, len(c), len(c)), dtype=xp.complex128)
    d[0, 0] = c@adjoint(c)
    d[1, 1] = b@adjoint(b)
    d[0, 1] = b@adj@adjoint(c)
    d[1, 0] = adjoint(d[0, 1])
    return d, host(s)


def _expect(d, operator):
    xp = array_module(d)
    x = xp.asarray(operator)
    if x.shape[-2:] != d.shape[-2:] or not bool(xp.all(xp.isfinite(x))):
        raise ValueError('expected a finite raw RKB operator in the original basis')
    return host(xp.einsum('...ij,abji->...ab', x, d))


def _components(a):
    """Return coefficients on the pseudospin matrices sigma_i/2."""
    scale = max(1., float(np.max(abs(a))))
    if (not np.max(abs(a-adjoint(a))) < 1.e-10*scale
            or not np.max(abs(np.trace(a, axis1=-2, axis2=-1))) < 1.e-10*scale):
        raise ArithmeticError('expected a Hermitian time-odd operator in the doublet')
    return np.einsum('...ij,pji->...p', a, _SIGMA).real


def _align(a):
    """A proper pseudospin rotation giving a signed symmetric polar factor."""
    u, s, vh = np.linalg.svd(a)
    if s[-1] < 1.e-9*max(1., s[0]):
        raise ValueError("singular pseudospin frame, select another frame or use frame='pair'")
    v = u@vh
    return np.copysign(1., np.linalg.det(v))*v.T


def _metric(system):
    xp = system.xp
    z = xp.zeros((system.m, system.m))
    kin = 2*xp.asarray(system.mol.intor_symmetric('int1e_kin'))
    return blocks(system.overlap, z, xp.kron(xp.eye(2), kin))


def _spin(system):
    """Physical spin Sigma/2, including the lower RKB components."""
    n, xp = system.n, system.xp
    a = xp.asarray(system.mol.intor('int1e_spsigmasp')).reshape(3, 4, n, n)
    lower = 1j*matrix(system.q, a[:, [3, 0, 1, 2]])
    s = system.overlap[:n, :n]
    upper = xp.stack([xp.kron(x, s) for x in xp.asarray(_SIGMA)])
    return .5*blocks(upper, xp.zeros_like(lower), lower)


def _magnetic(system, f):
    """Dirac alpha contracted with e_j cross F in raw RKB components.

    f contains <i|F_a d_b|k>. The scalar part is (F cross p)_j and
    the vector part is sigma_a (F_a d_j - delta_aj F dot grad).
    """
    xp = system.xp
    f = xp.asarray(f)
    t = f[0, 0]+f[1, 1]+f[2, 2]
    for i in range(3):
        f[i, i] -= t
    orbital = -1j*xp.stack([f[i, j]-f[j, i] for i, j in ((1, 2), (2, 0), (0, 1))])
    ls = matrix(xp.asarray(_SIGMA), f.swapaxes(0, 1))
    ls += xp.stack([xp.kron(xp.eye(2), x) for x in orbital])
    zero = xp.zeros_like(ls)
    return blocks(zero, system.c*ls, zero)


def _zeeman(system, origin):
    n = system.n
    with system.mol.with_common_orig(origin):
        f = system.mol.intor('int1e_irp', comp=9).reshape(3, 3, n, n)
    return _magnetic(system, f)


def _nuclear(system, k, zeta):
    return _magnetic(system, magnetic_pc._field_derivative(system.mol, k, zeta))


def _factor(mol, k, g_factors):
    isotope, g = nuclear_isotopes._magnetic(mol, k, g_factors)
    if not isinstance(g, Real) or isinstance(g, bool) or not np.isfinite(g):
        raise ValueError('give a finite real nuclear g factor')
    # The Dirac magnetic moment is already in the alpha operator. The
    # hyperfine spin here is always a pseudospin 1/2, even at high spin.
    value = nist.ALPHA**2*.5*(nist.E_MASS/nist.PROTON_MASS)*nist.HARTREE2J/nist.PLANCK*1.e-6
    return isotope, float(g), float(g)*value


@dataclass(frozen=True, repr=False)
class Hyperfine:
    """One nucleus. A[spin, nuclear] in MHz, reduced in bohr**-3."""
    atom: int
    default_isotope: int
    g_n: float
    zeta: float
    operator: np.ndarray
    reduced: np.ndarray
    A: np.ndarray

    @property
    def isotope(self):
        """Mass number of the selected or default nucleus."""
        return self.default_isotope

    @property
    def principal_magnitudes(self):
        """Frame-invariant singular values of A, ascending, in MHz."""
        return np.linalg.svd(self.A, compute_uv=False)[::-1]


@dataclass(frozen=True, repr=False)
class Doublet:
    """Fields act on the first index of g and second index of A.

    The 2 by 2 operators and densities use the original determinant pair.
    Tensor components are expressed in the requested pseudospin frame.
    """
    energy: float
    frame: str
    gauge: str
    balance: str
    origin: np.ndarray | None
    g: np.ndarray
    spin: np.ndarray
    zeeman: np.ndarray
    rotation: np.ndarray
    hyperfine: tuple
    overlap_singular_values: np.ndarray | None
    densities: object = field(repr=False)

    @property
    def G(self):
        """Lab-frame symmetric Zeeman metric."""
        return self.g@self.g.T

    @property
    def principal_magnitudes(self):
        """Frame-invariant singular values of g, ascending."""
        return np.linalg.svd(self.g, compute_uv=False)[::-1]

    def effective_g(self, direction):
        """Field-induced splitting per mu_B |B| in a lab-frame direction."""
        v = _vector(direction, 'direction')
        norm = np.linalg.norm(v)
        if not norm > 0.:
            raise ValueError('direction must be nonzero')
        return float(np.linalg.norm((v/norm)@self.g))

    def operator(self, raw):
        """Project any one-body raw RKB matrix to the original pair."""
        return _expect(self.densities, raw)

    def magnetic_response(self, temperature, field=(0., 0., 0.)):
        """Linear Zeeman Hamiltonian restricted to the doublet, K and T."""
        from .qdpt import _magnetic_response
        return _magnetic_response(np.zeros(2), self.zeeman, temperature, field)


def project(state, atoms=None, *, origin=None, magnetization='charge', g_factors=None,
            frame='g', gauge='common', balance='rkb'):
    """Project a single odd-electron determinant and its time reverse.

    Nuclear g factors or Isotope records may be supplied by atom index
    or element symbol.
    Magnetization follows the charge model, or use 'point' or a positive
    Gaussian exponent in bohr**-2. The common Zeeman origin defaults to
    the center of nuclear charge. The selected pair need not be isolated
    or stable. Common-origin calculations can depend on gauge origin.

    gauge='london' differentiates center-dependent AO phases anchored
    at the center of nuclear charge. balance='rmb' differentiates small
    functions in the uniform field. Both include two-body and metric
    terms for fixed determinant coefficients. Off-diagonal elements
    depend on this continuation of the pair. The default common/RKB
    projection uses bare one-body operators only.

    frame='g' makes g symmetric with all signs given by det(g). Use
    'spin' to symmetrize the physical-spin map instead, or 'pair' to
    retain the phase-dependent basis. Principal magnitudes and
    products such as g @ A can be compared across pair phases.
    """
    if not isinstance(state, x2c_spinor.Result):
        raise TypeError('use an x2c_spinor.Result')
    if balance not in ('rkb', 'rmb') or gauge not in ('common', 'london'):
        raise ValueError("choose 'rkb' or 'rmb' with 'common' or 'london' gauge")
    system = state._system
    system._check()
    if (np.any(system.field) or np.any(system.qfield)) and (gauge == 'london' or balance == 'rmb'):
        raise NotImplementedError('field-dependent magnetic bases require zero electric field')
    c = system.xp.vstack((state.large, state.small))@state.mo_coeff[:, :system.nelec]
    return _build(system, c, state.e_tot, atoms, origin, magnetization, g_factors, frame,
                  gauge, balance)


def _build(system, c, energy, atoms, origin, magnetization, g_factors, frame, gauge, balance):
    metric = _metric(system)
    d, s = _densities(c, metric)
    return _observables(system, d, s, energy, atoms, origin, magnetization, g_factors,
                        frame, gauge, balance, c, metric)


def _origin(mol, origin, gauge, balance):
    if balance not in ('rkb', 'rmb') or gauge not in ('common', 'london'):
        raise ValueError("choose 'rkb' or 'rmb' with 'common' or 'london' gauge")
    if gauge == 'london':
        if origin is not None:
            raise ValueError('a common origin applies only to the common gauge')
        return None
    if origin is None:
        return np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    return _vector(origin, 'origin')


def _observables(system, d, s, energy, atoms, origin, magnetization, g_factors, frame,
                 gauge='common', balance='rkb', c=None, metric=None, zeeman=None):
    if frame not in ('g', 'spin', 'pair'):
        raise ValueError("frame must be 'g', 'spin' or 'pair'")
    if g_factors is None:
        g_factors = {}
    if not isinstance(g_factors, Mapping):
        raise TypeError('g_factors must be a mapping by atom or symbol')
    mol = system.mol
    atoms = system._atoms(atoms)
    if len(set(atoms)) != len(atoms):
        raise ValueError('give distinct atom indices')
    origin = _origin(mol, origin, gauge, balance)
    if zeeman is None:
        if gauge == 'common' and balance == 'rkb':
            zeeman = _expect(d, _zeeman(system, origin))
        else:
            from ._spinor_magnetic import zeeman_matrix
            zeeman = zeeman_matrix(system, c, d, metric, origin, balance, energy-system.nuclear)
    g = _components(zeeman)
    spin = _components(_expect(d, _spin(system)))
    rotation = np.eye(3) if frame == 'pair' else _align(g if frame == 'g' else spin)
    records = []
    for k in atoms:
        zeta = magnetic_pc._zeta(mol, k, magnetization)
        isotope, g_n, factor = _factor(mol, k, g_factors)
        h = _expect(d, _nuclear(system, k, zeta))
        a = (_components(h)@rotation).T
        records.append(Hyperfine(k, isotope, g_n, zeta, h, a, a*factor))
    return Doublet(energy, frame, gauge, balance, origin, g@rotation, spin@rotation,
                   zeeman, rotation, tuple(records), s, d)


def _field_matrices(system, mol, origin, balance):
    """Twice the one-electron and metric derivatives in a uniform field."""
    n, xp, c = system.n, system.xp, system.c

    def odd(name):
        # The real integral stores -i times a time-odd operator.
        a = xp.asarray(mol.intor('int1e_'+name))
        if len(a) == 3:
            return 1j*xp.stack([xp.kron(xp.eye(2), v) for v in a])
        return 1j*matrix(system.q, a.reshape(3, 4, n, n)[:, [3, 0, 1, 2]])

    key = 'giao_' if origin is None else 'cg_'
    with mol.with_common_orig(np.zeros(3) if origin is None else origin):
        a = odd(key+'sa10sp')
        zero = xp.zeros_like(a)
        ll = sll = sss = zero
        if balance == 'rmb':
            # Replace sigma.p in each small function by sigma.(p+A).
            # Both sides of each small-component overlap differentiate.
            b = odd(key+'sa10nucsp')
            t = a+adjoint(a)
            ls, ss, sss = c*t, b+adjoint(b)-2.*c*c*t, t
        else:
            ls, ss = c*a, zero
        if origin is None:
            # London phase differences multiply the field-free integrals.
            t = odd('spgsp')
            ll, sll = odd('gnuc'), odd('govlp')
            ls += c*t
            ss = ss+odd('spgnucsp')-2.*c*c*t
            sss = sss+t
    return 2.*blocks(ll, ls, ss), 2.*blocks(sll, zero, sss)


def one_electron(mol, atoms=None, *, pair=0, gauge='london', balance='rmb', origin=None,
                 magnetization='charge', g_factors=None, frame='g', gpu=False, light_speed=None):
    """Magnetic tensors of an isolated one-electron Dirac doublet.

    pair is zero based in the positive spectrum. No ERIs are needed.
    gauge='london' includes the AO phase derivative. For gauge='common'
    the origin defaults to the nuclear charge center. balance='rmb'
    differentiates the restricted magnetic balance condition in a
    uniform field while 'rkb' keeps the zero-field small functions.
    Hyperfine operators in all cases use the unperturbed RKB functions.
    """
    from ._sf_dhf import positive
    if balance not in ('rkb', 'rmb') or gauge not in ('common', 'london'):
        raise ValueError("choose 'rkb' or 'rmb' with 'common' or 'london' gauge")
    if not isinstance(pair, Integral) or isinstance(pair, bool) or pair < 0:
        raise ValueError('pair must be a nonnegative integer')
    helper = x2c_spinor.fixed._helper(mol, False, light_speed, gpu, np.zeros(3), np.zeros(3))
    system = x2c_spinor._Core(*helper, mol.max_memory)
    if system.nelec != 1:
        raise ValueError('the direct Dirac eigensolver requires exactly one electron')
    if pair >= system.n:
        raise ValueError('pair outside the electronic space')
    e, p, _ = positive(system.h[None], system.c)
    i = int(pair)*2
    spectrum = host(e[0])
    epsilon = float(np.mean(spectrum[i:i+2]))
    tol = 1.e-8*max(1., abs(epsilon))
    if abs(spectrum[i]-spectrum[i+1]) > tol:
        raise ArithmeticError('Kramers partners are split')
    if np.count_nonzero(abs(spectrum-epsilon) < tol) != 2:
        raise ValueError('pair is not isolated from other electronic levels')
    v = p[0, :, i:i+1]
    if float(system.xp.linalg.norm(system.h@v-epsilon*v)) > tol:
        raise ArithmeticError('inaccurate electronic eigenvector in the RKB basis')
    return _build(system, system.ao@v, epsilon+system.nuclear, atoms, origin, magnetization,
                  g_factors, frame, gauge, balance)
