"""Projected AO and local RI domains for the FIC-NEVPT2 solver."""

from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np
from pyscf import df, lib, scf
from scipy.linalg import solve_triangular

from ._nevpt2_local_ri import fitting_centers
from .dlpno.reference_cpu import compute_doi


@dataclass
class Domain:
    """Orthonormal columns in the common external MO basis, diagonal Fock."""

    u: np.ndarray
    eps: np.ndarray
    # Raw PAO columns and the map to the orthonormal basis, needed only
    # when projecting sparsely stored three-centre integrals.
    columns: tuple | None = None
    transform: np.ndarray | None = None

    @property
    def size(self):
        return self.eps.size

    def truncate(self, density, cutoff):
        """PNOs, recanonicalized without leaving the retained eigenspace."""
        if cutoff == 0:
            return self
        w, v = np.linalg.eigh(0.5 * (density + density.T))
        keep = w > cutoff
        if keep.all():
            return self
        v = v[:, keep]
        eps, r = np.linalg.eigh(v.T @ (self.eps[:, None] * v))
        return Domain(self.u @ (v @ r), eps)


class Domains:
    """All active orbitals share one union. The empty key selects that union."""

    def __init__(
        self, mol, s, internal, nc, virtual, fv, t_cut_do, t_cut_doij, pao_tol
    ):
        self.nc = nc
        eps, u = np.linalg.eigh(fv)
        self.full = Domain(u, eps)
        self.doi = None
        self.maps = None
        self.raw = virtual
        if not (t_cut_do or t_cut_doij):
            return
        # P = C_v C_v^T S, projected into the supplied external space. This
        # also works when the reference has already removed linear dependence.
        x = virtual.T @ s
        lengths = np.linalg.norm(x, axis=0)
        valid = lengths > 1e-12
        x[:, valid] /= lengths[valid]
        x[:, ~valid] = 0.0
        projected = virtual @ x
        self.doi, pao, _ = compute_doi(mol, internal, projected, need_uv=False)
        if t_cut_do:
            self.raw = projected
            bf_atom = np.array([a[0] for a in mol.ao_labels(fmt=False)])
            self.maps = []
            for row in list(pao[:nc]) + [pao[nc:].max(axis=0)]:
                atom = np.unique(bf_atom[row > t_cut_do])
                self.maps.append(np.isin(bf_atom, atom) & valid)
        self._domain = lru_cache(maxsize=16)(
            partial(self._canonicalize, x, fv, pao_tol, self.full)
        )

    def columns(self, *keys):
        if self.maps is None:
            return tuple(range(self.raw.shape[1]))
        mask = np.logical_or.reduce([self.maps[i] for i in keys or (self.nc,)])
        return tuple(np.flatnonzero(mask))

    def __call__(self, *keys):
        if self.maps is None:
            return self.full
        return self._domain(self.columns(*keys))

    def diagonal_additions(self, pairs, screened_h):
        """Additional PAO columns needed for the H diagonals shared with D.

        A union over *surviving H partners* can be incomplete even when
        every individual pair has a large PAO domain. Compute the missing
        columns before any optional post-integral strongly contracted test.
        """
        if self.maps is None:
            return {}
        ordinary = [m.copy() for m in self.maps[: self.nc]]
        for i, j in pairs:
            if (i, j) not in screened_h:
                ordinary[i] |= self.maps[j]
                ordinary[j] |= self.maps[i]
        extra = {}
        for i, columns in enumerate(ordinary):
            missing = np.flatnonzero(self.maps[self.nc] & ~columns)
            if missing.size:
                extra[i] = tuple(map(int, missing))
        return extra

    @staticmethod
    def _canonicalize(x, fv, pao_tol, full, indices):
        if not indices:
            return Domain(np.zeros((len(fv), 0)), np.zeros(0), (), np.zeros((0, 0)))
        x = x[:, indices]
        # SVD avoids squaring the PAO condition number. pao_tol refers
        # to the eigenvalues of the normalized overlap.
        u, w, vh = np.linalg.svd(x, full_matrices=False)
        keep = w * w > pao_tol
        u = u[:, keep]
        lowdin = vh[keep].T / w[keep]
        if u.shape[1] == len(fv):
            return Domain(full.u, full.eps, indices, lowdin @ (u.T @ full.u))
        eps, r = np.linalg.eigh(u.T @ fv @ u)
        return Domain(u @ r, eps, indices, lowdin @ r)


class Exchange:
    """(i p | j q), i and j internal, p and q active or local external.

    Exact AO exchange for small controls. With auxbasis, keep three-centre
    integrals transformed on one index. Apply the Coulomb metric inverse
    *in the selected fitting domain* before forming any four-index block.
    """

    def __init__(self, mol, s, internal, nc, auxbasis, t_cut_mkn, memory):
        self.mol, self.internal = mol, internal
        self.auxbasis = auxbasis
        self.fit_sizes = []
        self.entries = self.dense_entries = 0
        self.maps = None
        self.separate_diagonal = (False,) * nc
        if auxbasis is None:
            return
        aux = df.addons.make_auxmol(mol, auxbasis)
        self.entries = self.dense_entries = internal.shape[1] * mol.nao * aux.nao
        room = memory * 1e6 - 8 * (self.entries + aux.nao**2)
        shell = int(np.diff(aux.ao_loc_nr()).max())
        if room < 8 * max(aux.nao**2, 3 * shell * mol.nao**2):
            raise MemoryError("Insufficient max_memory for dense local RI arrays")
        metric = aux.intor_symmetric("int2c2e")
        if t_cut_mkn:
            centers = fitting_centers(mol, aux, s, internal, nc, t_cut_mkn)
            self.separate_diagonal = tuple(
                not set(centers[nc]).issubset(g) for g in centers[:nc]
            )
            atom = np.array([a[0] for a in aux.ao_labels(fmt=False)])
            self.maps = [np.isin(atom, group) for group in centers]
        self._fit = lru_cache(maxsize=4)(partial(self._factorize, metric))
        n = mol.nao
        self.b = np.empty((internal.shape[1], n, aux.nao))
        loc = aux.ao_loc_nr()
        for a, b in _shell_blocks(loc, n, min(64 << 20, room / 3)):
            block = df.incore.aux_e2(
                mol, aux, aosym="s2ij", shls_slice=(0, mol.nbas, 0, mol.nbas, a, b)
            )
            mats = lib.unpack_tril(block.T)
            self.b[:, :, loc[a] : loc[b]] = (internal.T @ mats).transpose(1, 2, 0)

    @staticmethod
    def _factorize(metric, indices):
        m = metric if indices is None else metric[np.ix_(indices, indices)]
        return np.linalg.cholesky(m)

    def __call__(self, i, j, external, keys, domain=None):
        """Return [i, j, p, q]. Only one local integral block is live."""
        left, right = list(i), list(j)
        if self.auxbasis is None:
            # A batch of nonsymmetric densities, one for each (i,j).
            dm = np.einsum(
                "mi,nj->ijmn", self.internal[:, left], self.internal[:, right]
            )
            _, k = scf.hf.get_jk(
                self.mol,
                dm.reshape(-1, self.mol.nao, self.mol.nao),
                hermi=0,
                with_j=False,
            )
            s = (len(left), len(right), external.shape[1], external.shape[1])
            return (external.T @ k @ external).reshape(s)

        indices = None
        if self.maps is not None:
            indices = tuple(
                np.flatnonzero(np.logical_or.reduce([self.maps[k] for k in keys]))
            )
        chol = self._fit(indices)
        self.fit_sizes.append(len(chol))

        def factors(orb):
            b = self.b[orb]
            if indices is not None:
                b = b[:, :, indices]
            x = external.T @ b
            y = solve_triangular(
                chol, x.reshape(-1, len(chol)).T, lower=True, check_finite=False
            )
            return y.T.reshape(x.shape)

        x = factors(left)
        y = x if left == right else factors(right)
        return x[:, None] @ y[None].swapaxes(-1, -2)


class ReferenceExchange:
    """Transform the CAS reference's metric-orthogonalized RI factors once.

    For a full auxiliary domain each packed AO block already includes
    the inverse square root of the metric. A row subset of these factors
    has no atom-local interpretation. The driver only enters here at
    zero fitting-domain cutoff, even for localized virtual spaces.
    """

    def __init__(self, fit, internal, nc, memory, external=None):
        n, ni = internal.shape
        self.external = external
        m = n if external is None else external.shape[1]
        naux = fit.get_naoaux()
        if naux < 1:
            raise ValueError("the reference has no RI factors")
        self.fit_sizes = []
        self.separate_diagonal = (False,) * nc
        self.entries = self.dense_entries = ni * m * naux
        # Allow for prefetched packed blocks, unpacking and a transformed
        # tile. This counts only extra storage beyond the supplied fit.
        room = memory * 1e6 - 8 * self.entries
        batch = min(64, int(room // (8 * 4 * n * n)))
        if batch < 1:
            raise MemoryError("Insufficient max_memory for reference RI arrays")
        self.b = np.empty((ni, m, naux))
        offset = 0
        for packed in fit.loop(blksize=batch):
            end = offset + len(packed)
            if (
                packed.ndim != 2
                or packed.shape[1] != n * (n + 1) // 2
                or np.iscomplexobj(packed)
                or end > naux
                or len(packed) > batch
            ):
                raise ValueError("expected batches of real packed AO-pair RI factors")
            block = internal.T @ lib.unpack_tril(packed)
            if external is not None:
                # The canonical limit shares the same external basis for
                # all pairs. Transform the second AO index just once.
                block = block @ external
            self.b[:, :, offset:end] = block.transpose(1, 2, 0)
            del block
            offset = end
        if offset != naux:
            raise ValueError("incomplete reference RI factors")

    def __call__(self, i, j, external, keys, domain=None):
        left, right = list(i), list(j)
        self.fit_sizes.append(self.b.shape[-1])

        def factors(indices):
            # The requests are single orbitals or a contiguous active
            # range. Retain a view of the full table in either case.
            if indices == list(range(indices[0], indices[-1] + 1)):
                block = self.b[indices[0] : indices[-1] + 1]
            else:
                block = self.b[indices]
            if self.external is None:
                return external.T @ block
            if external is not self.external:
                raise ValueError("reference factors use a fixed external basis")
            return block

        x = factors(left)
        y = x if left == right else factors(right)
        return x[:, None] @ y[None].swapaxes(-1, -2)


class Dipoles:
    """Long-range exchange estimate for a pair with small differential overlap."""

    def __init__(self, mol, core, active, virtual, mass_origin=False):
        origin = mol.atom_coords().mean(axis=0)
        if mass_origin:
            mass = mol.atom_mass_list(isotope_avg=True)
            if sum(mass) > 0:
                origin = np.average(mol.atom_coords(), axis=0, weights=mass)
        with mol.with_common_orig(origin):
            r = mol.intor_symmetric("int1e_r", comp=3)
        cr = core.T @ r
        self.centres = np.einsum("xim,mi->ix", cr, core)
        self.ca = cr @ active
        self.cv = cr @ virtual
        ar = active.T @ r
        self.aa = ar @ active
        self.av = ar @ virtual
        self.active_centres = np.einsum("xtt->tx", self.aa)

    def single(self, i):
        """A uses a distinct separation for each u in (i t | u v)."""
        n = self.aa.shape[-1]
        result = np.empty((2, n, n, n))
        for u in range(n):
            r = self.centres[i] - self.active_centres[u]
            values = self._multipole(r, self.ca[:, i], self.aa[:, u])
            if values is None:
                return None
            result[:, :, u, :] = values
        return result

    def pair(self, i, j, domain):
        """Bound the dipole term, then use its oriented value for the tail."""
        a, b = [np.hstack([self.ca[:, k], self.cv[:, k] @ domain.u]) for k in (i, j)]
        return self.estimate(i, j, a, b)

    def estimate(self, i, j, a, b):
        return self._multipole(self.centres[i] - self.centres[j], a, b)

    @staticmethod
    def _multipole(r, a, b):
        distance = np.linalg.norm(r)
        if distance < 1e-10:
            return None
        u = r / distance
        bound = 2 * np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
        k = a.T @ b - 3 * np.outer(u @ a, u @ b)
        return bound / distance**3, k / distance**3


def _shell_blocks(loc, n, cap):
    """Keep the uncompressed AO tensor for one block near 64 MiB."""
    i = 0
    while i < len(loc) - 1:
        stop = loc[i] + max(1, int(cap // (8 * n * n)))
        j = max(i + 1, np.searchsorted(loc, stop, side="right") - 1)
        yield i, j
        i = j
