"""Stream the RHF Lambda external Fock estimate and retained response source."""
import numpy as np

from ._local_ee_pair_direct import _occupied, _self
from ._local_ee_pair_global import _to_single
from ._local_eom_external_checks import split_fock
from ._local_eom_pair_direct import _ea21_transpose
from ._local_eom_ri_factors import contract as ein


class FockModel:
    """Invert a pair-local Fock operator on the omitted doubles only."""

    def __init__(self, ref, min_gap):
        if not np.isfinite(min_gap) or min_gap < 0:
            raise ValueError('min_gap must be finite and nonnegative')
        f, u = ref._fock, ref.occupied
        n = len(u)
        self.eo = (u.T @ f[:n, :n] @ u).diagonal()
        self.f = f[n:, n:]
        self.threshold = min_gap
        self.minimum = np.inf
        self.norm2 = 0.

    def correction(self, p, residual):
        """Return the dual external increment in the active virtual frame."""
        i, j, q = p.i, p.j, p.q
        v, k = q.shape
        if k == v:
            return np.zeros_like(residual)
        eps, u = split_fock(self.f, q)
        den = eps[:, None]+eps[None, :]-self.eo[i]-self.eo[j]
        den[:k, :k] = np.inf
        gap = den.min()
        if not gap > self.threshold:
            raise RuntimeError(f'Lambda external gap {gap:g} at ({i},{j}) '
                               'is below the requested separation')
        self.minimum = min(self.minimum, float(gap))
        dx = -(u.T @ residual @ u)/den
        self.norm2 += (1 if i == j else 2)*np.sum(dx*dx)
        return u @ dx @ u.T


class Response:
    """Stream P K.T Q dY by ordered source pairs, without storing Q dY.

    This is the singlet EE transpose for zero input singles, including
    the fixed-T disconnected term. Its source frame is the virtual
    identity and its output frames are the retained Lambda domains.
    """

    def __init__(self, h, space, singles):
        self.h, self.space, self.singles = h, space, singles
        self.eye = np.eye(space.nvir)
        self.u = np.zeros_like(self.eye)
        self.w = np.zeros((space.nocc, space.nocc))
        self.y = np.zeros_like(h.t)
        self.parts = {ij: np.zeros((q.shape[1],)*2) for ij, q in space.blocks.items()}

    def accumulate(self, i, j, dx):
        h, blocks = self.h, self.space.blocks
        # Each orientation carries the left half-packing multiplicity.
        z = 2*dx
        d = h.d[:, j]
        self.u += z @ d[i].T
        self.w[:, i] -= ein('mab,ab->m', d, z)
        self.y -= h.y[:, :, i, j] @ z.T
        column = h.column(j)
        self.y[i] += _ea21_transpose(h, j, z[None], column=column)[0]+z @ self.singles[j]

        if (i, j) in blocks:
            self.parts[i, j] += _self(h, blocks[i, j], self.eye, z[None], True)[0]
        # A fixed source column of the adjoint is a row of the forward
        # occupied block. All ordered targets can share it.
        occ = _occupied(h, i, j, False)
        wa, wb = column[-2:]
        for km, q in blocks.items():
            target = self.parts[km]
            target += occ[km]*(q.T @ z @ q)
            k, m = km
            if i == k:
                a = q.T @ z @ (wa[m] @ q)
                target += 2*a-a.T
                target -= q.T @ z @ (wb[m] @ q)+(wb[m] @ q).T @ (z @ q)

    def finish(self):
        h, sp, parts = self.h, self.space, self.parts
        out = np.zeros((1, sp.size))
        y = self.y+_to_single(h, self.u[None], self.w[None], 2)[0]
        out[0, :sp.ns] = (h.u @ y).ravel()
        for (i, j), q in sp.blocks.items():
            g = h.g[:, j] @ q
            z = ein('n,ncd->cd', self.w[:, i], q.T @ g)-q.T @ self.u @ g[i]
            parts[i, j] += 2*z-z.T
        for p in sp.pairs:
            if p.size:
                a = .5*(parts[p.i, p.j]+parts[p.j, p.i].T)
                sp._put(out, p, a[None], None)
        return out[0]
