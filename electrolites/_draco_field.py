"""Mixed electric and geometric derivatives on moving EEQ conductor spheres."""
import numpy as np

from . import moist
from ._population import host


def gradient(solvent, dm, first, second):
    """D² of the conductor gradient in independent position and radius coordinates."""
    model, xp, surf = solvent.model, solvent._xp, solvent._host
    n = len(surf['area'])
    v = solvent._solute(dm)[0]
    q = solvent._matrix @ v
    q1 = (solvent._matrix @ solvent._potential(first)[0].T).T
    q2 = (solvent._matrix @ solvent._potential(second)[0].T).T
    zero = np.zeros((n, 3))
    fixed, radial = [], []
    for x, y, u, w in zip(first, second, q1, q2):
        # S q = -f v. At fixed v the gradient contracts S_X with
        # q q^T/(2 f). Differentiate the pair twice on the field path.
        pairs = [] if not model.f else [(.5*w/model.f, q), (u/model.f, u), (.5*q/model.f, w)]
        terms = moist._operator_adjoint(xp, surf, pairs, [])
        field = {key: host(value) for key, value in terms.items()}
        atoms, coords, exponent = solvent._nuclear(host(w), zero)
        field['coords'] += coords
        field['exponent'] += exponent
        # D²(q^T v_X) = q''^T v_X + 2 q'^T v'_X + q^T v''_X.
        for density, charge in ((dm, w), (x, 2.*u), (y, q)):
            part = solvent._electronic(density, host(charge), zero)
            atoms += part[0]
            field['coords'] += part[1]
            field['exponent'] += part[2]
        moved, dr = surf.adjoint(radii=True, **field)
        fixed.append(atoms+moved)
        radial.append(dr)
    jacobian = np.array([solvent._radii_pull(row) for row in np.eye(solvent.mol.natm)])
    return np.asarray(fixed), np.asarray(radial), jacobian
