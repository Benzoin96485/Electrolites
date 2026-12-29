"""Follow EOM roots using both full singles and doubles amplitudes."""

import numpy as np
from pyscf import gto

from ._charged_roots import unpack
from .eom_tracking import Selection


def _blocks(mc, u, sector, v, dual):
    """Embed the packed metric in ordinary Euclidean tensor coordinates."""
    a, b = unpack(mc, u, sector, v)
    if sector == 'EE':
        if u:
            # Antisymmetric hole and particle pairs both repeat twice.
            out = (*a, b[0] * .5, b[1], b[2] * .5)
        else:
            # Both sides are in the singlet Lambda metric.
            f = np.sqrt(3.)
            out = np.sqrt(2.) * a, .5 * ((1 + f) * b + (1 - f) * b.swapaxes(2, 3))
        return _normalized(out)
    if u:
        # Each same-spin pair is repeated twice in the unpacked tensor.
        out = (*a, b[0] / np.sqrt(2), b[1], b[2], b[3] / np.sqrt(2))
    else:
        # RHF 2h1p/2p1h metric 2-P. Its inverse applies to left vectors
        # stored as Euclidean duals. Eigenvalues for P=+1,-1 are 1,3.
        scale = 3.0 ** (-0.5 if dual else 0.5)
        swap = b.swapaxes(0, 1) if sector == 'IP' else b.swapaxes(1, 2)
        out = a, 0.5 * ((1 + scale) * b + (1 - scale) * swap)
    return _normalized(out)


def _normalized(out):
    norm = np.sqrt(sum(np.vdot(x, x) for x in out))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('tracking requires finite nonzero EOM roots')
    return tuple(x / norm for x in out)


def _project(sector, blocks, o, v):
    """Project a previous normalized vector into the new MO spaces."""
    if sector == 'EE':
        out = [h @ a @ p.T for h, p, a in zip(o, v, blocks)]
        for (i, j), b in zip(((0, 0), (0, 1), (1, 1)), blocks[len(o):]):
            out.append(np.einsum('ip,jq,ar,bs,pqrs->ijab', o[i], o[j], v[i], v[j], b,
                                 optimize=True))
        return tuple(out)
    ip = sector == 'IP'
    a = o if ip else v
    if len(blocks) == 2:
        spins = ((0, 0, 0),)
    elif ip:
        spins = ((0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1))
    else:
        spins = ((0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1))
    out = [c @ x for c, x in zip(a, blocks)]
    for (i, j, k), x in zip(spins, blocks[len(a) :]):
        out.append(np.einsum('ip,jq,kr,pqr->ijk', o[i], a[j], v[k], x, optimize=True))
    return tuple(out)


class _TwoSidedTracker:
    """Shared amplitude tracking. CVS also maintains a core reference."""

    def __init__(self, index=0, *, threshold=0.5):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError('index must be a nonnegative integer')
        if not 0 < threshold <= 1:
            raise ValueError('threshold must be in (0,1]')
        self.threshold = float(threshold)
        self._index = int(index)
        self._reference = None

    @property
    def index(self):
        return self._index

    def _commit(self, choice, reference):
        self._index, self._reference = choice.index, reference

    def _propose(self, mc, u, sector, spin, roots, nroots):
        if self._index >= nroots:
            raise ValueError('root window must include the previous index')
        coeff, mask, occ = mc.mo_coeff, mc.get_frozen_mask(), mc.nocc
        if not u:
            coeff, mask, occ = (coeff,), (mask,), (occ,)
        mo = [np.asarray(c)[:, m] for c, m in zip(coeff, mask)]
        holes = tuple(c[:, :n] for c, n in zip(mo, occ))
        particles = tuple(c[:, n:] for c, n in zip(mo, occ))
        mol, kind = mc.mol, (u, sector, spin)

        def blocks(i):
            return (
                _blocks(mc, u, sector, roots.right[i], False),
                _blocks(mc, u, sector, roots.left[i], True),
            )

        index, scores = self._index, None
        if self._reference is not None:
            old_kind, old_mol, oh, op, old = self._reference
            if (
                kind != old_kind
                or mol.nelec != old_mol.nelec
                or not np.array_equal(mol.atom_charges(), old_mol.atom_charges())
            ):
                raise ValueError('keep atoms, charge, spin and sector fixed during tracking')
            s = gto.intor_cross('int1e_ovlp', mol, old_mol)
            o = tuple(c.T @ s @ p for c, p in zip(holes, oh))
            v = tuple(c.T @ s @ p for c, p in zip(particles, op))
            proj = tuple(_project(sector, b, o, v) for b in old)
            scores = np.empty(nroots)
            for i in range(nroots):
                f, g = (sum(np.vdot(x, y) for x, y in zip(a, b)) for a, b in zip(proj, blocks(i)))
                scores[i] = np.sqrt(np.clip(f * g, 0.0, 1.0))
            index = int(np.argmax(scores))
            if (
                not np.isfinite(scores).all()
                or scores[index] < self.threshold
                or np.count_nonzero(scores[index] - scores <= 1e-10) > 1
            ):
                return Selection(self._index, False, scores), None
        return Selection(index, True, scores), (kind, mol.copy(), holes, particles, blocks(index))


class ChargedTracker(_TwoSidedTracker):
    """Track one isolated IP or EA root with both left and right amplitudes.

    Pass as `tracker=` with an explicit `nroots` window. The first
    successful call starts from the requested zero-based index. Keep
    atoms, frame, charge, spin and electron-removal/attachment sector
    fixed. Failed steps leave the accepted reference unchanged.
    """
