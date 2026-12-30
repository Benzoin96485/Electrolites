"""Real spatial integrals with complex Pauli factors for Dirac-Coulomb HF."""
import numpy as np

from ._sf_dhf import adjoint
from ._x2c_eri import _size


def quaternion(xp):
    """Scalar, i sigma_x, i sigma_y, i sigma_z."""
    return xp.asarray([[[1., 0.], [0., 1.]], [[0., 1j], [1j, 0.]],
                       [[0., 1.], [-1., 0.]], [[1j, 0.], [0., -1j]]])


def matrix(q, a):
    """Contract a real spatial quaternion to [alpha AOs, beta AOs]."""
    batch, n = a.shape[:-3], a.shape[-1]
    y = q.reshape(len(q), 4).T @ a.reshape(*batch, len(q), n*n)
    return y.reshape(*batch, 2, 2, n, n).swapaxes(-3, -2).reshape(*batch, 2*n, 2*n)


def _slices(mol, xp, max_memory):
    n, p = mol.nao, _size(mol.nao)
    # 1, 4, 16 real direct and exchange matrices, plus SCF matrices, DIIS,
    # eight real exchange RHSs, products and linalg work.
    base = 8*(21*(p*p+n**4)+5200*n*n)
    budget = max_memory*1.e6
    if xp is not np:
        pool = xp.get_default_memory_pool()
        avail = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            avail = min(avail, pool.get_limit()-pool.used_bytes())
        budget = min(budget, avail)
    loc = list(map(int, mol.ao_loc_nr()))
    width = 16*8*5*n**3
    minimum = width*max(np.diff(loc))
    if base+minimum > budget:
        raise MemoryError(f'spinor Coulomb integrals need at least '
                          f'{(base+minimum)/1.e6:.2f} MB')
    limit = max(minimum, min(budget-base, 256.e6))
    chunks, first, peak = [], 0, base
    while first < mol.nbas:
        end = first+1
        while end < mol.nbas and width*(loc[end+1]-loc[first]) <= limit:
            end += 1
        lo, hi = loc[first], loc[end]
        chunks.append(((first, end)+(0, mol.nbas)*3, lo, hi))
        peak = max(peak, base+width*(hi-lo))
        first = end
    return chunks, peak/1.e6


class Coulomb:
    """LL|LL, SS|LL and SS|SS in the AO-value and AO-gradient convention.

    Direct pairs are lower triangular, respectively symmetric for the
    scalar coefficient and skew for each vector coefficient. Exchange
    keeps the full spatial pair order. Spin is contracted after multiplying
    by the real kernels. No transformed complex four-spinor ERIs are held.
    """
    def __init__(self, mol, xp, max_memory):
        self.n = n = mol.nao
        self.xp, self.q = xp, quaternion(xp)
        self.i, self.j = xp.tril_indices(n)
        self.weights = xp.where(self.i == self.j, 1., 2.)
        self.chunks, self.workspace_mb = _slices(mol, xp, max_memory)
        self.ll = self._build(mol, 'int2e', 1, 1)
        self.sl = self._build(mol, 'int2e_spsp1', 4, 1)
        self.ss = self._build(mol, 'int2e_spsp1spsp2', 4, 4)

    def _build(self, mol, kind, a, b):
        xp, n = self.xp, self.n
        p = _size(n)
        direct = xp.empty((a, p, b, p))
        exchange = xp.empty((a, b, n, n, n, n))
        # The second electron is the slow Pauli index in libcint.
        ia, ib = [(3, 0, 1, 2) if k == 4 else (0,) for k in (a, b)]
        order = xp.asarray([j*a+i for i in ia for j in ib])
        for shls, lo, hi in self.chunks:
            raw = mol.intor(kind, shls_slice=shls)
            g = xp.asarray(raw).reshape(a*b, hi-lo, n, n, n)[order]
            del raw
            g = g.reshape(a, b, hi-lo, n, n, n)
            exchange[:, :, lo:hi] = g.transpose(0, 1, 2, 5, 3, 4)
            rows = slice(_size(lo), _size(hi))
            q = g[:, :, self.i[rows]-lo, self.j[rows]]
            direct[:, rows] = q[:, :, :, self.i, self.j].transpose(0, 2, 1, 3)
            del q, g
        return direct.reshape(a*p, b*p), exchange.reshape(a*b*n*n, n*n)

    def _charge(self, d, size):
        # Tr[Q_b D_lk] paired with (k,l) lower triangular. Hermiticity
        # reduces each pair and its transpose to twice the real part.
        n, xp = self.n, self.xp
        dm = d.reshape(-1, 2, n, 2, n).swapaxes(2, 3)[:, :, :, self.j, self.i]
        t = xp.einsum('xab,nbak->nxk', self.q[:size], dm)
        return (self.weights*t.real).reshape(len(d), -1)

    def _potential(self, v):
        n, xp = self.n, self.xp
        a = v.reshape(len(v), -1, len(self.i))
        g = xp.zeros((*a.shape[:2], n, n))
        g[:, :, self.i, self.j] = a
        g[:, 0, self.j, self.i] = a[:, 0]
        if a.shape[1] == 4:
            g[:, 1:, self.j, self.i] = -a[:, 1:]
            g[:, 1:, xp.arange(n), xp.arange(n)] = 0.
        return matrix(self.q[:a.shape[1]], g)

    def _exchange(self, w, d, a, b):
        n, xp = self.n, self.xp
        dm = d.reshape(-1, 2, n, 2, n).transpose(2, 4, 0, 1, 3)
        x = xp.ascontiguousarray(dm, dtype=xp.complex128).reshape(n*n, -1)
        # Each real kernel acts on eight real spin-density columns per RHS.
        y = (w @ x.view(xp.float64)).view(xp.complex128).reshape(a, b, -1, 2, 2)
        k = xp.einsum('aij,abpjk,bkl->pil', self.q[:a], y, self.q[:b], optimize=True)
        return k.reshape(n, n, -1, 2, 2).transpose(2, 3, 0, 4, 1).reshape(-1, 2*n, 2*n)

    def jk(self, d):
        """Coulomb and exchange for one or a batch of Hermitian raw densities."""
        m, xp = 2*self.n, self.xp
        shape = d.shape
        d = d.reshape(-1, 2*m, 2*m)
        large, small = self._charge(d[:, :m, :m], 1), self._charge(d[:, m:, m:], 4)
        j = xp.zeros(d.shape, dtype=xp.complex128)
        j[:, :m, :m] = self._potential(large@self.ll[0].T+small@self.sl[0])
        j[:, m:, m:] = self._potential(large@self.sl[0].T+small@self.ss[0].T)
        k = xp.empty_like(j)
        k[:, :m, :m] = self._exchange(self.ll[1], d[:, :m, :m], 1, 1)
        k[:, m:, :m] = self._exchange(self.sl[1], d[:, m:, :m], 4, 1)
        k[:, :m, m:] = adjoint(k[:, m:, :m])
        k[:, m:, m:] = self._exchange(self.ss[1], d[:, m:, m:], 4, 4)
        return j.reshape(shape), k.reshape(shape)
