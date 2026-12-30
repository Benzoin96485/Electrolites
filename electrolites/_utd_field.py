"""Track an unrestricted root between two close electric fields at fixed nuclei."""
import numpy as np

from . import _tda_cpcm
from ._population import array_module, host
from ._utd_second import Space
from .soc_td import _diagonalize


def _project(td, state, c, s, space, tda):
    """Overlap with every single determinant, including the other spin's spectator.

    Occupied determinants factor between spins. A pair of different-spin
    replacements retains the product of the two off-diagonal minors.
    """
    xp = space.xp
    left = c.swapaxes(-1, -2) @ s @ td._scf.mo_coeff
    det = 1.
    parts = []
    for n, full in zip(td._scf.mol.nelec, left):
        a = full[:n, :n]
        if n:
            det *= xp.linalg.det(a)
            inv = xp.linalg.inv(a)
        else:
            inv = a
        col = inv @ full[:n, n:]
        row = full[n:, :n] @ inv
        parts.append((inv, col, row, full[n:, n:]-row @ full[:n, n:]))
    if not .97 <= float(abs(det)) <= 1.+1.e-7:
        raise ValueError('small occupied overlap under the field, reduce step')

    def project(block):
        active = [xp.asarray(x) for x in block]
        spectator = sum((x*col).sum() for x, (_, col, _, _) in zip(active, parts))
        return det*space.pack([schur @ x.T @ inv+row*spectator
                               for x, (inv, col, row, schur) in zip(active, parts)])

    x, y = td.xy[state-1]
    return project(x), None if tda else project(y)


def select(td, state, other, s, tda):
    """Track a single root against the entire displaced excitation spectrum."""
    bare, solvent = other, None
    if getattr(other._scf, 'with_solvent', None) is not None:
        bare, solvent = _tda_cpcm.prepare(other, unrestricted=True)
        solvent.build()
        solvent.check_ground(bare._scf)
    mf = bare._scf
    xp = array_module(mf.mo_coeff)
    c, occ = xp.asarray(mf.mo_coeff), host(mf.mo_occ)
    space = Space(mf, c, occ, solvent)
    energies, u, v = _diagonalize(space.a, space.b, tda, space.n, xp, 1.e-8)
    px, py = _project(td, state, c, s, space, tda)
    positive = px @ u
    if tda:
        norm = 1.
    else:
        positive -= py @ v
        negative = px @ v-py @ u
        norm = float(xp.sqrt(positive @ positive+negative @ negative))
    index = int(xp.argmax(abs(positive)))
    overlap = float(abs(positive[index]))
    if not (overlap >= .98 and overlap >= .98*norm):
        raise ValueError(f'field TD state overlap {overlap:.6g}, reduce step and check the root')

    def unpack(vector):
        return tuple(z.T for z in space.split(vector[:, index]))

    other.e = energies[index:index+1]
    other.xy = [(unpack(u), 0 if tda else unpack(v))]
    other.nstates = 1
    other.converged = np.array([True])
    return index, overlap
