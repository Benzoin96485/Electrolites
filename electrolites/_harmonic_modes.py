"""Mass-weighted harmonic normal modes for internal vibrations."""

import numpy as np
from pyscf.data import nist


def _internal(coords, mass):
    """Orthonormal mass-weighted displacements without translations and rotations.

    Treat a rotation with singular value below 1e-4 of the largest
    singular value as redundant, including nearly linear input rounded
    to a few decimal places.
    """
    n, m = len(mass), mass*nist.AMU2AU
    r = coords-m @ coords/m.sum()
    rigid = np.concatenate([np.broadcast_to(np.eye(3)[:, None], (3, n, 3)),
                            np.cross(np.eye(3)[:, None], r)/np.sqrt((r**2).sum()/n)])
    rigid = (rigid*np.sqrt(m/m.sum())[:, None]).reshape(6, -1)
    _, s, v = np.linalg.svd(rigid)
    return v[np.count_nonzero(s > 1e-4*s[0]):]


def _normal_modes(coords, mass, h):
    """Signed harmonic energies (Eh) and orthonormal mass-weighted rows.

    Inputs are Cartesian coordinates in bohr, masses in amu, and a
    symmetric Cartesian Hessian (3N, 3N) in Eh/bohr**2. Negative energies
    indicate imaginary frequencies.
    """
    vib, m = _internal(coords, mass), mass*nist.AMU2AU
    root = np.repeat(np.sqrt(m), 3)
    k, u = np.linalg.eigh(vib @ (h/root[:, None]/root) @ vib.T)
    return np.sign(k)*np.sqrt(abs(k)), u.T @ vib
