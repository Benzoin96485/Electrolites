"""Projected AO and local RI domains for the FIC-NEVPT2 solver."""
from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np
from pyscf import df, lib, scf
from scipy.linalg import solve_triangular

from .dlpno import setup
from .dlpno.reference_cpu import compute_doi


@dataclass
class Domain:
    """Orthonormal columns in the common external MO basis, diagonal Fock."""
    u: np.ndarray
    eps: np.ndarray

    @property
    def size(self):
        return self.eps.size

    def truncate(self, density, cutoff):
        """PNOs, recanonicalized without leaving the retained eigenspace."""
        if cutoff == 0:
            return self
        w, v = np.linalg.eigh(.5 * (density + density.T))
        keep = w > cutoff
        if keep.all():
            return self
        v = v[:, keep]
        eps, r = np.linalg.eigh(v.T @ (self.eps[:, None] * v))
        return Domain(self.u @ (v @ r), eps)


class Domains:
    """All active orbitals share one union. The empty key selects that union."""

    def __init__(self, mol, s, internal, nc, virtual, fv, t_cut_do, t_cut_doij, pao_tol):
        self.nc = nc
        eps, u = np.linalg.eigh(fv)
        self.full = Domain(u, eps)
        self.doi = None
        self.maps = None
        if not (t_cut_do or t_cut_doij):
            return
        # P = C_v C_v^T S, projected into the supplied external space. This
        # also works when the reference has already removed linear dependence.
        x = virtual.T @ s
        lengths = np.linalg.norm(x, axis=0)
        valid = lengths > 1e-12
        x[:, valid] /= lengths[valid]
        x[:, ~valid] = 0.
        self.doi, pao, _ = compute_doi(mol, internal, virtual @ x, need_uv=False)
        if t_cut_do:
            bf_atom = np.array([a[0] for a in mol.ao_labels(fmt=False)])
            self.maps = []
            for row in list(pao[:nc]) + [pao[nc:].max(axis=0)]:
                atom = np.unique(bf_atom[row > t_cut_do])
                self.maps.append(np.isin(bf_atom, atom) & valid)
        self._domain = lru_cache(maxsize=16)(partial(self._canonicalize, x, fv, pao_tol,
                                                   self.full))

    def __call__(self, *keys):
        if self.maps is None:
            return self.full
        mask = np.logical_or.reduce([self.maps[i] for i in keys or (self.nc,)])
        return self._domain(tuple(np.flatnonzero(mask)))

    @staticmethod
    def _canonicalize(x, fv, pao_tol, full, indices):
        if not indices:
            return Domain(np.zeros((len(fv), 0)), np.zeros(0))
        x = x[:, indices]
        # SVD avoids squaring the PAO condition number. pao_tol refers
        # to the eigenvalues of the normalized overlap.
        u, w, _ = np.linalg.svd(x, full_matrices=False)
        u = u[:, w * w > pao_tol]
        if u.shape[1] == len(fv):
            return full
        eps, r = np.linalg.eigh(u.T @ fv @ u)
        return Domain(u @ r, eps)


class Exchange:
    """(i p | j q), i and j internal, p and q active or local external.

    Exact AO exchange for small controls. With auxbasis, keep three-centre
    integrals transformed on one index. Apply the Coulomb metric inverse
    *in the selected fitting domain* before forming any four-index block.
    """

    def __init__(self, mol, s, internal, nc, auxbasis, t_cut_mkn):
        self.mol, self.internal = mol, internal
        self.auxbasis = auxbasis
        self.fit_sizes = []
        self.maps = None
        if auxbasis is None:
            return
        aux = df.addons.make_auxmol(mol, auxbasis)
        metric = aux.intor_symmetric('int2c2e')
        if t_cut_mkn:
            pops = setup.mulliken_atom_pops(mol, s, internal).T
            self.maps = []
            atom = np.array([a[0] for a in aux.ao_labels(fmt=False)])
            for p in list(pops[:nc]) + [np.max(abs(pops[nc:]), axis=0)]:
                keep = abs(p) > t_cut_mkn
                if not keep.any():
                    raise ValueError('t_cut_mkn leaves an empty auxiliary domain')
                self.maps.append(keep[atom])
        self._fit = lru_cache(maxsize=4)(partial(self._factorize, metric))
        n = mol.nao
        self.b = np.empty((internal.shape[1], n, aux.nao))
        loc = aux.ao_loc_nr()
        for a, b in _shell_blocks(loc, n):
            block = df.incore.aux_e2(mol, aux, aosym='s2ij',
                                    shls_slice=(0, mol.nbas, 0, mol.nbas, a, b))
            mats = lib.unpack_tril(block.T)
            self.b[:, :, loc[a]:loc[b]] = (internal.T @ mats).transpose(1, 2, 0)

    @staticmethod
    def _factorize(metric, indices):
        m = metric if indices is None else metric[np.ix_(indices, indices)]
        return np.linalg.cholesky(m)

    def __call__(self, i, j, external, keys):
        """Return [i, j, p, q]. Only one local integral block is live."""
        left, right = list(i), list(j)
        if self.auxbasis is None:
            # A batch of nonsymmetric densities, one for each (i,j).
            dm = np.einsum('mi,nj->ijmn', self.internal[:, left], self.internal[:, right])
            _, k = scf.hf.get_jk(self.mol, dm.reshape(-1, self.mol.nao, self.mol.nao),
                                 hermi=0, with_j=False)
            s = (len(left), len(right), external.shape[1], external.shape[1])
            return (external.T @ k @ external).reshape(s)

        indices = None
        if self.maps is not None:
            indices = tuple(np.flatnonzero(np.logical_or.reduce([self.maps[k] for k in keys])))
        chol = self._fit(indices)
        self.fit_sizes.append(len(chol))

        def factors(orb):
            b = self.b[orb]
            if indices is not None:
                b = b[:, :, indices]
            x = external.T @ b
            y = solve_triangular(chol, x.reshape(-1, len(chol)).T, lower=True, check_finite=False)
            return y.T.reshape(x.shape)
        x = factors(left)
        y = x if left == right else factors(right)
        return x[:, None] @ y[None].swapaxes(-1, -2)


class Dipoles:
    """Long-range exchange estimate for a pair with small differential overlap."""

    def __init__(self, mol, core, active, virtual):
        with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
            r = mol.intor_symmetric('int1e_r', comp=3)
        cr = core.T @ r
        self.centres = np.einsum('xim,mi->ix', cr, core)
        self.ca = cr @ active
        self.cv = cr @ virtual

    def pair(self, i, j, domain):
        """Bound the dipole term, then use its oriented value for the tail."""
        r = self.centres[i] - self.centres[j]
        distance = np.linalg.norm(r)
        if distance < 1e-10:
            return None
        u = r / distance
        a, b = [np.hstack([self.ca[:, k], self.cv[:, k] @ domain.u]) for k in (i, j)]
        bound = 2 * np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
        k = a.T @ b - 3 * np.outer(u @ a, u @ b)
        return bound / distance**3, k / distance**3


def _shell_blocks(loc, n):
    """Keep the uncompressed AO tensor for one block near 64 MiB."""
    i = 0
    while i < len(loc) - 1:
        stop = loc[i] + max(1, (64 << 20) // (8 * n * n))
        j = max(i + 1, np.searchsorted(loc, stop, side='right') - 1)
        yield i, j
        i = j
