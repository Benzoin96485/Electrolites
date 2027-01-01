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

__all__ = ['kernel', 'from_response', 'Result']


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
    reduced = dd*(_UNIT/nist.NUC_MAGNETON**2*1.e-19)
    return Result(pairs, sites, dd, reduced, _hz(dd, pairs, sites), err, response)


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
