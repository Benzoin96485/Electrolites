"""Fixed widths for electric and magnetic probes of SCF and MP2 energies."""
from collections.abc import Mapping

import numpy as np

from . import nuclear_isotopes as ni
from .magnetic_pc import _zeta


def exponents(mol, specification, name, *, points=None):
    """Return one exponent per site. Unspecified entries are point probes."""
    count = mol.natm if points is None else len(points)
    if isinstance(specification, Mapping):
        entries = specification.items()
    else:
        entries = enumerate([specification]*count)
    zeta = np.zeros(count)
    for k, value in entries:
        if not ni._integer(k) or not 0 <= k < count:
            raise ValueError(f'{name} requires zero-based site indices')
        if not (isinstance(value, str) and value in ('point', 'charge')
                or ni._number(value) and value > 0.):
            raise ValueError(f"{name} must be 'point', 'charge' or a positive finite "
                             'Gaussian exponent in bohr**-2')
        if value == 'charge':
            if points is not None:
                raise ValueError('an off-nucleus probe has no charge model')
            zeta[k] = _zeta(mol, k, value)
        elif value != 'point':
            zeta[k] = float(value)
    return zeta
