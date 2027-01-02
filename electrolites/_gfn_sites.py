"""Immutable point charge data shared by native GFN and the xTB executable."""
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import numpy as np

# Same length convention as the ORCA 7 input parser.
_ORCA_BOHR = .5291772083
# xTB 6.8.0, src/setparam.f90 (pcem_dummyatom=7) and the seventh
# entries of chemicalHardness in src/xtb/gfn{1,2}.f90.
_NITROGEN = {1: .476106, 2: .461493}


def _real(name, data):
    if isinstance(data, np.ndarray) and data.dtype.kind in 'iuf':
        a = data
    else:
        a = np.asarray(data, dtype=object)
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in a.flat):
            raise ValueError(f'{name} must be real')
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite')
    return a


@dataclass(frozen=True, init=False)
class PointCharges:
    """Fixed sites in bohr with signed charges in e and hardness in Eh.

    Use coords of shape (n, 3), charges of shape (n,) and a positive
    scalar hardness or one value per site. Inputs are copied. A zero
    charge is a valid test site. No site-site interactions are added.
    """
    _data: bytes = field(repr=False)
    size: int

    def __init__(self, coords, charges, hardness=1000.):
        x = _real('coords', coords)
        q = _real('charges', charges)
        h = _real('hardness', hardness)
        if q.ndim != 1 or not q.size or x.shape != (q.size, 3):
            raise ValueError('provide (n, 3) coords and (n,) charges with n > 0')
        if h.shape not in ((), q.shape) or np.any(h <= 0.):
            raise ValueError('use positive scalar or (n,) hardness')
        data = np.column_stack((x, q, np.broadcast_to(h, q.shape)))
        object.__setattr__(self, '_data', data.tobytes())
        object.__setattr__(self, 'size', len(q))

    @property
    def _array(self):
        return np.frombuffer(self._data, dtype=float).reshape(self.size, 5)

    @property
    def coords(self):
        return self._array[:, :3]

    @property
    def charges(self):
        return self._array[:, 3]

    @property
    def hardness(self):
        return self._array[:, 4]

    def write_xtb(self, path):
        """Write all sites in the external xTB format with explicit hardness."""
        data = self._array[:, [3, 0, 1, 2, 4]]
        np.savetxt(path, data, fmt='%.17g', header=str(self.size), comments='')

    @classmethod
    def from_orca(cls, path, *, hardness=None, external_gfn=None):
        """Read a count and n rows of charge, x, y, z in angstrom.

        Defaults to native ORCA 7 (1000 Eh). For ORCA's external xTB
        route set external_gfn to 1 or 2 to use the nitrogen hardness.
        An explicit hardness replaces the native default.
        """
        if external_gfn is not None:
            if (isinstance(external_gfn, bool) or not isinstance(external_gfn, Integral)
                    or external_gfn not in _NITROGEN or hardness is not None):
                raise ValueError('use external_gfn=1 or 2 without explicit hardness')
            hardness = _NITROGEN[external_gfn]
        elif hardness is None:
            hardness = 1000.
        a = _rows(path, 4)
        return cls(a[:, 1:]/_ORCA_BOHR, a[:, 0], hardness)

    @classmethod
    def from_xtb(cls, path):
        """Read a count and n rows of charge, x, y, z (bohr), numeric hardness."""
        a = _rows(path, 5)
        return cls(a[:, 1:4], a[:, 0], a[:, 4])


def _rows(path, width):
    rows = [s.split() for s in Path(path).read_text().splitlines() if s.strip()]
    if (not rows or len(rows[0]) != 1 or int(rows[0][0]) != len(rows)-1 or len(rows) < 2
            or any(len(row) != width for row in rows[1:])):
        raise ValueError(f'expected site count followed by rows of {width} values')
    return np.array(rows[1:], dtype=float)
