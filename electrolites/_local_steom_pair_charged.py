"""Principal IP and EA doublets and normalized operators in retained frames."""
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.linalg import svdvals

from . import local_steom, steom
from ._local_eom_overlap import _block, dot
from ._local_eom_ri_residual import _parts
from ._local_eom_space import LocalSpace, _extend


@dataclass(frozen=True)
class History:
    """Charged roots in reduced coordinates and active-space normalization."""
    steps: tuple[local_steom.Step, ...]
    space: LocalSpace
    right: np.ndarray
    charged: steom.Charged
    active: np.ndarray
    correction: np.ndarray
    inverse: np.ndarray

    def doubles(self, m):
        """One normalized operator, in local occupied and MO virtual indices."""
        space = self.space
        n, v = space.nocc, space.nvir
        x = self.inverse[:, m] @ self.right
        ip = space.sector == 'IP'
        z = np.empty((n*n, v) if ip else (n, v, v))
        for p, q in enumerate(space.blocks):
            b = _block(space, x, p)
            z[p] = q @ b if ip else q @ b.reshape((q.shape[1],)*2) @ q.T
        return z.reshape(n, n, v) if ip else z


class _Basis:
    """Optional CVS mask within the retained charged coordinates."""

    def __init__(self, space, holes):
        self.size = self.source_size = space.size
        self.full_size = space.full_size
        self.cvs = self.pairs = self.indices = None
        if holes is None:
            return
        weights = (space.occupied[holes]**2).sum(axis=0)
        if np.any((weights > 1e-14) & (weights < 1-1e-14)):
            raise ValueError('CVS requires separate core and valence LMOs in the pair reference')
        core = weights > .5
        self.pairs = core[:, None] | core[None, :]
        self.cvs = np.r_[holes, np.repeat(self.pairs.ravel(), space.ranks.ravel())]
        self.indices = np.flatnonzero(self.cvs)
        self.size = len(self.indices)
        self.full_size = int(holes.sum()+space.nvir*self.pairs.sum())

    def expand(self, rows):
        if self.indices is None:
            return rows
        out = np.zeros((*rows.shape[:-1], self.source_size))
        out[..., self.indices] = rows
        return out

    def compress(self, rows):
        return rows if self.indices is None else rows[..., self.indices]


def _weights(space, x):
    """Spin-adapted doublet fractions, including exchange across pair frames."""
    ns = space._offset[0]
    one = np.sum(x[:, :ns]**2, axis=1)
    two = 2*np.sum(x[:, ns:]**2, axis=1)
    for p, q in enumerate(space.blocks):
        r = _block(space, x, p)
        if space.sector == 'IP':
            i, j = divmod(p, space.nocc)
            t = j*space.nocc+i
            y = _block(space, x, t) @ (space.blocks[t].T @ q)
        else:
            y = r.reshape(len(r), q.shape[1], q.shape[1]).swapaxes(1, 2).reshape(r.shape)
        two -= np.sum(r*y, axis=1)
    return one/(one+two)


def _residual(problem, space, basis, rows, energies, add):
    """Full right residual norms, with optional enlargement from their strips."""
    first, stream = _parts(problem._dressed(space), problem._op, space, rows, energies,
                           False, bool(add))
    if basis.cvs is not None:
        first *= basis.cvs[:first.shape[1]]
    err = np.sum(first**2, axis=1)
    n, v = space.nocc, space.nvir
    blocks = list(space.blocks)
    for j, (x, reverse) in enumerate(stream):
        if basis.pairs is not None:
            x *= basis.pairs[:, j, None]
            if add:
                reverse *= basis.pairs[:, j, None]
        err += np.sum(x*x, axis=(1, 2))
        if not add:
            continue
        if space.sector == 'EA':
            z = np.vstack((x, x.swapaxes(1, 2))).reshape(-1, v)
            blocks[j] = _extend(blocks[j], z, add)
        else:
            for i in range(j+1):
                p = i*n+j
                z = np.vstack((x[:, i], reverse[:, i]))
                blocks[p] = blocks[j*n+i] = _extend(blocks[p], z, add)
    return np.sqrt(err), LocalSpace(space.sector, space.occupied, tuple(blocks)) if add else space


def follow(problem, space, q, holes, tol, max_cycle, solver, target, add, max_steps,
           indices, min_singles, exclusion):
    """Follow one principal span, with the same normalization as canonical STEOM."""
    sector = space.sector
    steps, prev = [], None
    for i in range(max_steps+1):
        basis = _Basis(space, holes)
        e, x, _, projected = local_steom._principal(
            partial(problem.action, space), problem.diagonal(space), basis, q, tol,
            max_cycle, solver, problem.cc.max_memory, indices.get(sector))
        room = add if target is not None and i < max_steps else 0
        full, larger = _residual(problem, space, basis, x, e, room)
        r1 = x[:, :len(q)]
        ortho = np.linalg.qr(x.T)[0].T[None]
        overlap = None if prev is None else svdvals(dot(prev[0], space, prev[1], ortho)[0])
        steps.append(local_steom.Step(basis.size, basis.full_size, e, projected, full,
                                      svdvals(q.T @ r1.T), overlap))
        if target is None or np.all(full <= target):
            break
        if i == max_steps:
            raise RuntimeError(f'{sector} residual {full.max():.3g} exceeds target {target:g}')
        if larger.size <= space.size:
            raise RuntimeError(f'{sector} domain stalled above the residual target')
        prev, space = (space, ortho), larger
    weight = _weights(space, x)
    keep = weight >= (min_singles if holes is None else 0.)
    if not keep.any():
        raise RuntimeError(f'no {sector} root passes min_singles, weights {weight}')
    # Transform the identity instead of all the doubles. The resulting
    # matrix maps reduced right roots to active operators, including exclusions.
    q, s1, inverse = steom._normalize(q, r1, np.eye(len(x)), keep, exclusion)
    charged = steom.Charged(e, weight, keep, projected, r1)
    return History(tuple(steps), space, x, charged, q, s1, inverse)
