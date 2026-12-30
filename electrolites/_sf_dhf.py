"""Restricted kinetic balance for spin-free HF and shared spinor utilities."""
import numpy as np

from ._population import array_module, host
from ._x2c_eri import _exchange, _indices, _size, _tiles


def adjoint(a):
    return a.swapaxes(-1, -2).conj()


def blocks(ll, ls, ss):
    """Stack three square blocks with the conjugate LS partner."""
    xp = array_module(ll)
    return xp.concatenate((xp.concatenate((ll, ls), axis=-1),
                           xp.concatenate((adjoint(ls), ss), axis=-1)), axis=-2)


def kinetic_basis(mol, maps):
    """Common orthonormal RKB basis, scalar core and initial lower rotation."""
    tr = maps.tr
    xp, n, c = maps.xp, mol.nao, tr.c
    # Low eigenvalues of a wide kinetic spectrum lose relative accuracy.
    # Rebuild the small-component metric before subtracting the rest mass.
    t2 = 2.*xp.asarray(mol.intor_symmetric('int1e_kin'))
    u = tr.b/maps.p
    rotation = xp.linalg.cholesky(u.T @ t2 @ u).T
    q = xp.linalg.inv(rotation)
    ao = blocks(tr.b, xp.zeros((n, n)), u @ q)
    r = q/maps.p[:, None]
    ss = r.T @ tr.w @ r - 2.*c*c*xp.eye(n)
    h = blocks(tr.v, c*tr.b.T @ t2 @ ao[n:, n:], ss)
    return ao, h, rotation


class Coulomb:
    """Coulomb and exchange blocks for arbitrary real RKB spin densities.

    Physical small coefficients multiply grad(chi), without 1/(2c).
    LS and SL exchange require a general, nonsymmetric transition density.
    """
    def __init__(self, mol, xp, max_memory):
        self.xp = xp
        self.n = n = mol.nao
        p = _size(n)
        # Three scalar Coulomb blocks, two diagonal exchange blocks and
        # one n^2 by n^2 LS kernel. Allow temporary tiles, Fock and DIIS.
        self.workspace_mb = 8*(14*p*p + 230*n*n)/1.e6
        budget = max_memory
        if xp is not np:
            pool = xp.get_default_memory_pool()
            available = xp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
            if pool.get_limit():
                available = min(available, pool.get_limit() - pool.used_bytes())
            budget = min(budget, available/1.e6)
        if self.workspace_mb > budget:
            raise MemoryError(f'scalar Dirac-Coulomb HF needs {self.workspace_mb:.2f} MB')
        self.pair = _indices(xp, n)
        self.i, self.j = xp.tril_indices(n)
        self.w = xp.where(self.i == self.j, 1., 2.)
        self.ll, self.sl, self.ss = (xp.asarray(mol.intor(key, aosym='s4')) for key in
                                     ('int2e', 'int2e_pp1', 'int2e_pp1pp2'))
        self.kll, self.kss = _exchange(self.ll, n), _exchange(self.ss, n)
        self.kls = xp.empty((n*n, n*n))
        # A mixed block is not symmetric within the (i,l) or (j,k)
        # exchange pair. Keep the full pair order for both indices.
        idx = xp.arange(n*n)
        i, lidx = idx//n, idx % n
        for sl in _tiles(n*n):
            self.kls[sl] = self.sl[self.pair[lidx[sl, None], lidx],
                                   self.pair[i[sl, None], i]]

    def jk(self, d):
        """Return spin-summed J and spin-resolved K in the gradient basis."""
        n, i, j, pair = self.n, self.i, self.j, self.pair
        dl, ds = d[:, i, j]*self.w, d[:, i+n, j+n]*self.w
        al, az = dl.sum(axis=0), ds.sum(axis=0)
        jl = (self.ll @ al+self.sl.T @ az)[pair]
        js = (self.sl @ al+self.ss @ az)[pair]
        j = blocks(jl, self.xp.zeros_like(jl), js)
        kl, ks = (dl @ self.kll.T)[:, pair], (ds @ self.kss.T)[:, pair]
        kls = (d[:, :n, n:].reshape(len(d), -1) @ self.kls.T).reshape(-1, n, n)
        return j, blocks(kl, kls, ks)


class Extrapolator:
    """Common DIIS coefficients for the two spin blocks in an orthonormal basis."""
    def __init__(self, xp, space=8):
        self.xp = xp
        self.space = space
        self.focks = []
        self.errors = []

    def update(self, fock, error):
        xp = self.xp
        self.focks.append(fock)
        self.errors.append(error.ravel())
        if len(self.errors) > self.space:
            self.errors.pop(0)
            self.focks.pop(0)
        if len(self.errors) == 1:
            return fock
        # Differences relative to the latest error enforce sum c_i=1
        # even in a rank-deficient subspace. Only a small Gram matrix
        # reaches the host. Keep the AO work on the selected backend.
        delta = xp.stack(self.errors[:-1]) - self.errors[-1]
        y = xp.concatenate((delta, self.errors[-1][None, :]), axis=0)
        gram = host((y @ y.conj().T).real)
        c = np.linalg.lstsq(gram[:-1, :-1], -gram[:-1, -1], rcond=1.e-14)[0]
        if np.max(abs(c)) > 1.e4:
            return fock
        out = fock.copy()
        for a, f in zip(c, self.focks[:-1], strict=True):
            out += float(a)*(f-fock)
        return .5*(out+adjoint(out))


def eigenpairs(f):
    """Resolve the electronic manifold in the presence of a large rest energy.

    Separate two-dimensional eigensolves avoid a device batched Jacobi
    orthogonality floor. Correct the Rayleigh residual across well-separated
    levels to recover digits lost to the scale of the negative continuum.
    Skip rotations inside numerical degeneracies.
    """
    xp = array_module(f)
    pairs = [xp.linalg.eigh(a) for a in f]
    e, u = (xp.stack(x) for x in zip(*pairs, strict=True))
    eye = xp.eye(f.shape[-1])

    def orth(c):
        return c @ (1.5*eye-.5*(adjoint(c) @ c))

    u = orth(u)
    off = adjoint(u) @ (f @ u)
    gap = e[:, None, :] - e[:, :, None]
    # Avoid using perturbation theory inside an unresolved eigenspace.
    sep = xp.abs(gap) > xp.maximum(1.e-6, 1.e5*xp.abs(off))
    rot = xp.where(sep, off/xp.where(sep, gap, 1.), 0.)
    u = orth(u + u @ rot)
    return xp.sum(u.conj()*(f @ u), axis=1).real, u


def positive(f, c):
    """Require n electron and n positron solutions on either side of -c²."""
    xp = array_module(f)
    n = f.shape[-1]//2
    e, p = eigenpairs(f)
    if not (float(xp.max(e[:, n-1])) < -c*c < float(xp.min(e[:, n]))):
        raise ValueError('the positive and negative RKB spectra are not separated at -c^2')
    return e[:, n:], p[:, :, n:], e[:, :n]


def occupied(c, nelec):
    xp = array_module(c)
    # Some atom and high spin references have an empty beta space.
    out = xp.zeros((len(c), c.shape[1], c.shape[1]))
    for s, n in enumerate(nelec):
        if n:
            cp = c[s, :, :n]
            out[s] = cp @ cp.T
    return out


def decouple(pos):
    """Remove the unitary polar factor of the positive large components."""
    xp = array_module(pos)
    n = pos.shape[-1]
    # Use separate LAPACK calls also on CuPy for arbitrary matrix sizes.
    maps = []
    for p in pos:
        u, s, v = xp.linalg.svd(p[:n], full_matrices=False)
        if float(s.min()) < 1.e-8:
            raise ArithmeticError('singular large components in RKB decoupling')
        maps.append(p @ adjoint(u @ v))
    return xp.stack(maps)
