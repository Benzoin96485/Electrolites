"""Indirect nuclear spin-spin interactions of Dirac-Coulomb determinants."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import combinations
from numbers import Integral

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import ELEMENTS

from . import nuclear_isotopes as ni, spinor_magnetic_response as mr, x2c_spinor as sp
from ._population import array_module, host

__all__ = ['kernel', 'from_response', 'sternheim', 'diamagnetic', 'Diamagnetic', 'Result']


@dataclass(frozen=True)
class Diamagnetic:
    """Sternheim orbital term before conversion to reduced or Hz units.

    Each block contains an energy derivative with respect to nuclear
    magnetic moments, in the same units and pair order as Result.
    """
    pairs: tuple
    large: object
    small: object

    @property
    def energy_derivative(self):
        return self.large+self.small


@dataclass(frozen=True)
class Result:
    """Oriented pairs with tensor axes (first nucleus, second nucleus).

    energy_derivative uses unscaled nuclear moments in atomic units.
    K is in 1e19 T^2/J and J in Hz. reciprocity_error is the maximum
    absolute discrepancy between the two response orders in atomic units.
    """
    pairs: tuple
    isotopes: dict
    energy_derivative: object
    K: object
    J: object
    reciprocity_error: float
    magnetic: mr.Result
    diamagnetic: Diamagnetic | None = None

    @property
    def J_diamagnetic(self):
        """Sternheim term in Hz, absent for explicit response calculations."""
        if self.diamagnetic is not None:
            return _hz(self.diamagnetic.energy_derivative, self.pairs, self.isotopes)
        return None

    @property
    def K_iso(self):
        return self.K.trace(axis1=-2, axis2=-1)/3.

    @property
    def J_iso(self):
        return self.J.trace(axis1=-2, axis2=-1)/3.

    def couplings(self):
        """Host dictionary of isotropic Hz for nmr_spectrum.simulate."""
        return dict(zip(self.pairs, host(self.J_iso).tolist(), strict=True))

    def with_isotopes(self, masses):
        """Replace magnetic parameters without changing the electronic calculation."""
        new = _sites(self.magnetic, self.pairs, masses, self.isotopes)
        return replace(self, isotopes=new, J=_hz(self.energy_derivative, self.pairs, new))


def _pairs(atoms, pairs):
    valid = set(atoms)
    if pairs is None:
        pairs = combinations(atoms, 2)
    checked = []
    for pair in pairs:
        a, b = pair
        if a == b or any(not isinstance(i, Integral) or isinstance(i, bool) or i not in valid
                         for i in (a, b)):
            raise ValueError('each pair requires two distinct selected real nuclei')
        checked.append((int(a), int(b)))
    if not checked or len(set(checked)) != len(checked):
        raise ValueError('expected one or more distinct ordered pairs')
    return tuple(checked)


def _sites(r, pairs, masses, defaults=None):
    if masses is None:
        masses = {}
    if not isinstance(masses, Mapping):
        raise TypeError('masses must map atom indices or symbols to isotopes')
    z = dict(zip(r.atoms, r.charges, strict=True))
    selected = dict.fromkeys(k for pair in pairs for k in pair)
    symbols = {k: ELEMENTS[z[k]] for k in selected}
    for k in masses:
        if not ((ni._integer(k) and k in selected)
                or (isinstance(k, str) and k in symbols.values())):
            raise ValueError(f'unrequested isotope site or symbol {k!r}')
    out = {}
    for k in selected:
        source = None if defaults is None else defaults[k]
        v = masses.get(k, masses.get(symbols[k], source))
        if isinstance(v, ni.Isotope):
            if v.Z != z[k]:
                raise ValueError(f'isotope does not match atom {k}')
            out[k] = v
        else:
            out[k] = ni.lookup(z[k], v)
    return out


# Each nuclear moment operator includes 1/c^2. The incident variables
# couple to moments in electronic atomic units, before the mass factor.
_UNIT = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2


def _hz(dd, pairs, sites):
    xp = array_module(dd)
    gg = xp.asarray([sites[i].g_N*sites[j].g_N for i, j in pairs])
    return dd*(_UNIT/nist.PLANCK)*gg[:, None, None]


def from_response(response, pairs=None, *, masses=None):
    """Extract couplings from a scalar, static, undamped magnetic response.

    Select pairs in the atom numbering of the molecule, even if the
    response was computed with a reordered subset. Setting masses to
    a mapping of mass numbers or Isotope objects changes only the Hz
    conversion. Use both (a,b) and (b,a) to request both orders.
    """
    if not isinstance(response, mr.Result):
        raise TypeError('expected a spinor_magnetic_response.Result')
    r = response.response
    if not np.isscalar(r.frequency) or r.frequency != 0. or r.damping:
        raise ValueError('supply a scalar static undamped magnetic response')
    pairs = _pairs(response.atoms, pairs)
    sites = _sites(response, pairs, masses)
    raw = r.alpha[3:, 3:].real
    xp = array_module(raw)
    n = len(response.atoms)
    # alpha[operator,source] is minus the energy second derivative.
    blocks = raw.reshape(n, 3, n, 3)
    order = {k: i for i, k in enumerate(response.atoms)}
    i, j = xp.asarray([(order[a], order[b]) for a, b in pairs]).T
    left, right = blocks[i, :, j, :], blocks[j, :, i, :].swapaxes(-1, -2)
    err = float(xp.max(xp.abs(left-right)))
    if not err <= 1.e-8*max(float(xp.max(xp.abs(left))), 1.e-9)+1.e-13:
        raise ArithmeticError('inconsistent nuclear response orders')
    dd = -.5*(left+right)
    return _result(pairs, sites, dd, err, response)


def _result(pairs, sites, dd, err, response, dia=None):
    reduced = dd*(_UNIT/nist.NUC_MAGNETON**2*1.e-19)
    return Result(pairs, sites, dd, reduced, _hz(dd, pairs, sites), err, response, dia)


def kernel(state, pairs=None, *, masses=None, magnetization='charge', negative=True,
           fixed_axis=False, density=False, max_memory=None):
    """Dirac-Coulomb indirect couplings in a fixed RKB basis.

    The default includes the full negative-energy subspace. The bare
    nuclear dipole interaction is excluded. Only atoms present in the
    requested pairs are driven. Pass a converged x2c_spinor.Result.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    pairs = _pairs(state._system._atoms(None), pairs)
    atoms = tuple(dict.fromkeys(k for pair in pairs for k in pair))
    sites = ni.select(state.mol, masses, atoms=atoms)
    r = mr.kernel(state, atoms=atoms, magnetization=magnetization, negative=negative,
                  density=density, fixed_axis=fixed_axis, max_memory=max_memory)
    return from_response(r, pairs, masses=sites)


def _spatial_densities(state):
    """Real spin traces on the spatial and derivative basis, respectively."""
    from ._spinor_second import _basis
    sys = state._system
    m, xp, d = sys.m, sys.xp, state.rkb_density
    aux, t = _basis(sys.mol)

    def trace(dm):
        n = len(dm)//2
        return (dm[:n, :n]+dm[n:, n:]).real

    # Raw small coefficients already contain the kinetic-balance scale.
    # sigma.p = -i sum_a sigma_a d_a. sys.q[1:] is i sigma.
    p = -xp.einsum('ast,aip->spti', sys.q[1:], xp.asarray(t)).reshape(2*aux.nao, m)
    return (sys.mol, trace(d[:m, :m])), (aux, trace(p @ d[m:, m:] @ p.conj().T))


def _diamagnetic(state, pairs, exponents, nquad):
    from .nmr import dso_integral
    sys = state._system
    xp = sys.xp
    xyz = sys.mol.atom_coords()

    def block(mol, dm):
        values = {}
        for i, j in pairs:
            if (j, i) in values:
                values[i, j] = values[j, i].T
                continue
            z = exponents[i], exponents[j]
            op = dso_integral(mol, xyz[i], xyz[j], nquad, zetas=z)
            w = xp.einsum('abij,ji->ab', xp.asarray(op), dm)
            # (mu_i x F_i).(mu_j x F_j), row = mu_i, column = mu_j.
            values[i, j] = xp.eye(3)*xp.trace(w)-w.T
        return xp.stack([values[p] for p in pairs])/sys.c**4

    return Diamagnetic(pairs, *(block(m, d) for m, d in _spatial_densities(state)))


def diamagnetic(state, pairs=None, *, magnetization='charge', nquad=48):
    """Evaluate the diagonal four-component Sternheim term without a response solve.

    Use the same nuclear magnetizations as in spinor_magnetic_response.
    nquad is the Gauss-Legendre order of the auxiliary radial integral.
    """
    if not isinstance(state, sp.Result):
        raise TypeError('expected an x2c_spinor.Result')
    sys = state._system
    sys._check()
    pairs = _pairs(sys._atoms(None), pairs)
    atoms = tuple(dict.fromkeys(k for pair in pairs for k in pair))
    atoms, zeta = mr._nuclei(sys, atoms, magnetization)
    return _diamagnetic(state, pairs, dict(zip(atoms, zeta, strict=True)), nquad)


def sternheim(state, pairs=None, *, masses=None, magnetization='charge', nquad=48,
              fixed_axis=False, density=False, max_memory=None):
    """Static positive-energy response plus the Sternheim approximation.

    The returned magnetic response and its optional first-order densities
    contain electronic rotations only. The total coupling also includes
    both diagonal blocks of the local orbital diamagnetic operator.
    Use kernel() instead for explicit negative-energy rotations.
    """
    dia = diamagnetic(state, pairs, magnetization=magnetization, nquad=nquad)
    pos = kernel(state, dia.pairs, masses=masses, magnetization=magnetization, negative=False,
                 fixed_axis=fixed_axis, density=density, max_memory=max_memory)
    return _result(pos.pairs, pos.isotopes, pos.energy_derivative+dia.energy_derivative,
                   pos.reciprocity_error, pos.magnetic, dia)
