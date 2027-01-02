"""Fixed widths for electric and magnetic probes of the MP2 energy."""
from collections.abc import Mapping

import numpy as np

from . import nuclear_isotopes as ni
from .magnetic_pc import _zeta


def exponents(mol, specification, name):
    """Return one exponent per atom. Unspecified entries are point probes."""
    if isinstance(specification, Mapping):
        entries = specification.items()
    else:
        entries = enumerate([specification]*mol.natm)
    zeta = np.zeros(mol.natm)
    for k, value in entries:
        if not ni._integer(k) or not 0 <= k < mol.natm:
            raise ValueError(f'{name} requires zero-based site indices')
        if not (isinstance(value, str) and value in ('point', 'charge')
                or ni._number(value) and value > 0.):
            raise ValueError(f"{name} must be 'point', 'charge' or a positive finite "
                             'Gaussian exponent in bohr**-2')
        zeta[k] = _zeta(mol, k, value)
    return zeta
