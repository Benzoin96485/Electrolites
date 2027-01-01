"""Fixed MOIST radii for element and atom-specific cavity definitions.

Pass a RadiiSet as radii_table to moist.attach or pressure.attach, or as
table to drop.for_molecule. Override values are in angstrom. The output
of resolve is in bohr unless explicitly requested otherwise.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf.data.elements import charge as nuclear_charge

__all__ = ['RadiiSet', 'NAMES']

# Native MOIST tables and explicit ORCA input use slightly different
# angstrom/bohr conversions. Both are visible in the .cpcm atom block.
# mctc-lib v0.6.1 uses hbar / (me * c * alpha) with CODATA 2018 inputs.
_MOIST_BOHR = .5291772109044924
_ORCA_BOHR = .5291772083

# Numeric parameters in angstrom, indexed from H at position zero.
# Source: MOIST ba52c8c, src/moist/data/radii.f90. See M3_MOIST_RADII.md
# for the independent 704-entry ORCA 7 audit and the coverage of each set.
# GAUSS and ORCA_RADII share these unscaled numbers. BONDI omits transition
# metals and uses different Li, Br and Sr entries.
_GAUSS = (
    1.10, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, 2.75, 2.31,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 1.63, 1.40, 1.39,
    1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.50, 2.00, 2.00,
    2.00, 2.00, 2.00, 2.00, 2.00, 1.63, 1.72, 1.58, 1.93, 2.17,
    2.06, 2.06, 1.98, 2.16, 3.43, 2.68, 2.00, 2.00, 2.00, 2.00,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 1.72, 1.66, 1.55,
    1.96, 2.02, 2.07, 1.97, 2.02, 2.20, 3.48, 2.83, 2.00, 2.00,
    2.00, 1.86, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
)

_BONDI = {3: 1.81, 35: 1.83, 38: 2.49}
_BONDI_RANGE = (*range(1, 21), *range(31, 39), *range(49, 57), *range(81, 89))

# The two conductor models have different fallback radii and exceptions.
_CPCM = {
    1: 1.3, 2: 1.638, 3: 1.404, 4: 1.053, 5: 2.0475, 6: 2,
    7: 1.83, 8: 1.72, 9: 1.72, 10: 1.8018, 11: 1.755, 12: 1.638,
    13: 2.153, 14: 2.2, 15: 2.106, 16: 2.16, 17: 2.05, 35: 2.16,
    53: 2.32, 78: 2.0124, 79: 2.0124,
}
_COSMO = {
    1: 1.3, 2: 1.638, 3: 1.57, 4: 1.053, 5: 2.048, 6: 2,
    7: 1.83, 8: 1.72, 9: 1.72, 10: 1.8018, 11: 1.8, 12: 1.638,
    13: 2.153, 14: 2.2, 15: 2.106, 16: 2.16, 17: 2.05, 18: 2.2,
    22: 2.293, 30: 1.626, 32: 2.7, 33: 2.35, 34: 2.2, 35: 2.16,
    36: 2.363, 49: 2.258, 50: 2.55, 51: 2.41, 52: 2.41, 53: 2.32,
    54: 2.527, 82: 2.36, 83: 2.422, 84: 2.305, 85: 2.363, 86: 2.574,
}

_SMD = (
    1.20, 1.40, 1.82, 1.53, 1.92, 1.85, 1.89, 1.52, 1.73, 1.54,
    2.27, 1.73, 1.84, 2.47, 2.12, 2.49, 2.38, 1.88, 2.75, 2.31,
    2.16, 1.87, 1.79, 1.89, 1.97, 1.94, 1.92, 1.84, 1.86, 2.10,
    1.87, 2.11, 1.85, 1.90, 3.06, 2.02, 3.03, 2.49, 2.19, 1.86,
    2.07, 2.09, 2.09, 2.07, 1.95, 2.02, 2.03, 2.30, 1.93, 2.17,
    2.06, 2.06, 1.98, 2.16, 3.43, 2.68, 2.40, 2.35, 2.39, 2.29,
    2.36, 2.29, 2.33, 2.37, 2.21, 2.29, 2.16, 2.35, 2.27, 2.42,
    2.21, 2.12, 2.17, 2.10, 2.17, 2.16, 2.02, 2.09, 2.17, 2.09,
    1.96, 2.02, 2.07, 1.97, 2.02, 2.20, 3.48, 2.83, 2.60, 2.37,
    2.43, 2.40, 2.21, 2.43, 2.44, 2.45, 2.44, 2.45, 2.45, 2.45,
    2.46, 2.46, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45,
    2.45, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45, 2.45,
)

_D3 = (
    1.09155, 0.86735, 1.74780, 1.54910, 1.60800, 1.45515, 1.31125, 1.24085,
    1.14980, 1.06870, 1.85410, 1.74195, 2.00530, 1.89585, 1.75085, 1.65535,
    1.55230, 1.45740, 2.12055, 2.05175, 1.94515, 1.88210, 1.86055, 1.72070,
    1.77310, 1.72105, 1.71635, 1.67310, 1.65040, 1.61545, 1.97895, 1.93095,
    1.83125, 1.76340, 1.68310, 1.60480, 2.30880, 2.23820, 2.10980, 2.02985,
    1.92980, 1.87715, 1.78450, 1.73115, 1.69875, 1.67625, 1.66540, 1.73100,
    2.13115, 2.09370, 2.00750, 1.94505, 1.86900, 1.79445, 2.52835, 2.59070,
    2.31305, 2.31005, 2.28510, 2.26355, 2.24480, 2.22575, 2.21170, 2.06215,
    2.12135, 2.07705, 2.13970, 2.12250, 2.11040, 2.09930, 2.00650, 2.12250,
    2.04900, 1.99275, 1.94775, 1.87450, 1.72280, 1.67625, 1.62820, 1.67995,
    2.15635, 2.13820, 2.05875, 2.00270, 1.93220, 1.86080, 2.53980, 2.46470,
    2.35215, 2.21260, 2.22970, 2.19785, 2.17695, 2.21705,
)

_TABLES = {
    'gauss': tuple(1.2*x for x in _GAUSS),
    'orca_radii': _GAUSS,
    'cpcm_radii': tuple(_CPCM.get(i, 2.223 if i <= 54 else 2.34) for i in range(1, 119)),
    'cosmo_radii': tuple(_COSMO.get(i, 2.223) for i in range(1, 95)),
    'smd': _SMD,
    'bondi': tuple(_BONDI.get(i, _GAUSS[i-1]) if i in _BONDI_RANGE else None
                   for i in range(1, 89)),
    'd3': _D3,
}
NAMES = tuple(_TABLES)


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{label} must be finite and positive')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f'{label} is too large') from exc
    if not 0. < value < np.inf:
        raise ValueError(f'{label} must be finite and positive')
    return value


def _index(index, kind):
    if isinstance(index, bool) or not isinstance(index, Integral):
        raise ValueError(f'invalid {kind} index {index!r}')
    if index < 0 or (kind == 'element' and not 1 <= index <= 118):
        raise ValueError(f'invalid {kind} index {index!r}')
    return int(index)


def _overrides(values, kind):
    if values is None:
        return ()
    if not isinstance(values, Mapping):
        raise ValueError(f'{kind} overrides must be an index to radius mapping')
    return tuple(sorted((_index(k, kind), _positive(v, f'{kind} radius'))
                        for k, v in values.items()))


def _unit(unit):
    if not isinstance(unit, str) or unit.lower() not in ('bohr', 'angstrom'):
        raise ValueError("unit must be 'Bohr' or 'Angstrom'")
    return unit.lower() == 'bohr'


@dataclass(frozen=True, init=False)
class RadiiSet:
    """An ORCA 7 fixed-radius specification shared by all cavity components.

    name is one of gauss, orca_radii, cpcm_radii, cosmo_radii, smd, bondi,
    d3. Only orca_radii accepts scale_gauss (default 1.2). elements maps
    atomic numbers to radii. atoms maps zero-based atom positions to radii
    and takes precedence. Both use final, unscaled angstrom values. Inputs
    are copied into immutable pairs so a later mutation cannot move a cavity.
    """
    name: str
    scale_gauss: float | None
    elements: tuple
    atoms: tuple

    def __init__(self, name='gauss', *, scale_gauss=None, elements=None, atoms=None):
        if not isinstance(name, str) or name.lower() not in _TABLES:
            raise ValueError(f'unknown MOIST radii set {name!r}, choose one of {NAMES}')
        name = name.lower()
        if name == 'orca_radii':
            scale_gauss = 1.2 if scale_gauss is None else _positive(scale_gauss, 'scale_gauss')
        elif scale_gauss is not None:
            raise ValueError("scale_gauss applies only to 'orca_radii'")
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'scale_gauss', scale_gauss)
        object.__setattr__(self, 'elements', _overrides(elements, 'element'))
        object.__setattr__(self, 'atoms', _overrides(atoms, 'atom'))

    def _radius(self, z, override, bohr):
        conversion = _ORCA_BOHR
        if override is not None:
            value = override
        else:
            table = _TABLES[self.name]
            if z > len(table) or table[z-1] is None:
                raise ValueError(f'no {self.name} radius for Z={z}, supply an override')
            value = table[z-1]
            if self.name == 'orca_radii':
                value *= self.scale_gauss
            else:
                conversion = _MOIST_BOHR
        value = value/conversion if bohr else value
        if not 0. < value < np.inf:
            raise ValueError(f'invalid resolved radius for Z={z}')
        return value

    def element(self, z, *, unit='Bohr'):
        """Return the radius for atomic number z before atom-specific overrides."""
        z = _index(z, 'element')
        return self._radius(z, dict(self.elements).get(z), _unit(unit))

    def resolve(self, mol, *, unit='Bohr'):
        """Return one radius per atom in the current molecular ordering."""
        bohr = _unit(unit)
        elements, atoms = dict(self.elements), dict(self.atoms)
        if any(i >= mol.natm for i in atoms):
            raise ValueError('atom index outside the molecule')
        values = []
        for i, symbol in enumerate(mol.elements):
            # ECP effective nuclear charges are not atomic numbers.
            z = _index(nuclear_charge(symbol), 'element')
            values.append(self._radius(z, atoms.get(i, elements.get(z)), bohr))
        return np.array(values)
