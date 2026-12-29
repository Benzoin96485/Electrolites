"""Memory-bounded determinant contractions for AC0, AC0D and NEVPTS.

D[pq,I] = <I|E_pq|0>. Only the outer Gram matrix D D^T and two
integral-weighted three-operator products are needed. With symmetric ERIs

    W[X,w]       = sum_xy (Xw|xy) D[xy]
    plus[X,t]    = sum_w E_wt W[X,w]
    minus[X,t]   = sum_w E_tw W[X,w].

The results are inner products of plus and minus with D. X ranges over
the active orbitals for the singles eigenproblem and the core or virtual
orbitals for components VI and VII. See docs/M4_AC0_LARGE.md.
"""
import numpy as np
from pyscf.fci import cistring
from scipy.sparse import csr_matrix

from electrolites._population import host


def _rotate3(a, u):
    """Transform three trailing orbital indices without a Kronecker product."""
    n = len(u)
    for _ in range(3):
        a = (a.reshape(-1, n) @ u).reshape(a.shape).transpose(0, 3, 1, 2)
    return a


def _action(link, n, plus):
    """Signed string map on (orbital, string). A link (a,i,J,s) from I
    means <I|E_ia|J> = s. These matrices act on just one spin at a time.
    """
    na = len(link)
    a, i, j, sign = link.transpose(2, 0, 1)
    if not plus:
        a, i = i, a
    rows = a * na + np.arange(na)[:, None]
    cols = i * na + j
    return csr_matrix((sign.ravel().astype(float), (rows.ravel(), cols.ravel())),
                      shape=(n*na, n*na))


class _StringMap:
    """One operator per leading X, with the opposite spin contiguous."""

    def __init__(self, xp, link, n, plus):
        op = _action(link, n, plus)
        self.rows = op.shape[0]
        self.xp = xp
        if xp is np:
            self.op = op
        else:
            self.row, self.col, self.sign = (xp.asarray(a) for a in
                                            (op.indptr, op.indices, op.data))
            # Each output has exactly one writer. Long offsets keep X*n*D
            # addressing valid when there are more than 2^31 elements.
            self.kernel = xp.ElementwiseKernel(
                'raw float64 w, raw I ptr, raw I col, raw float64 sign, '
                'int64 rows, int64 nb', 'float64 out',
                """
                long long row = (i / nb) % rows;
                long long offset = (i / (rows * nb)) * rows * nb + i % nb;
                double sum = 0.0;
                for (long long k=ptr[row]; k<ptr[row+1]; ++k)
                    sum += sign[k] * w[offset + (long long) col[k] * nb];
                out = sum;
                """, 'ac0_string_map')

    def __call__(self, w, nb, out):
        if self.xp is np:
            work = w.reshape(-1, self.rows, nb)
            dest = out.reshape(work.shape)
            for k, v in enumerate(work):
                dest[k] = self.op @ v
        else:
            self.kernel(w, self.row, self.col, self.sign, self.rows, nb, out.ravel())


class CIBlocks:
    """Excitation columns in fixed-opposite-spin tiles.

    The tile target covers D, W and one of the two images of W. The
    smallest tile contains all strings of the spin being acted on.
    """

    def __init__(self, xp, ci, n, nelec, workspace_mb):
        self.xp, self.n = xp, n
        self.ci = xp.asarray(ci, dtype=np.float64, order="C")
        self.target = max(1, int(workspace_mb * 2**20 / (24 * n*n)))
        self.peak_columns = 0
        la = cistring.gen_linkstr_index(range(n), nelec[0])
        lb = la if nelec[0] == nelec[1] else cistring.gen_linkstr_index(range(n), nelec[1])
        self.links = la, lb
        alpha = xp.asarray(la, dtype=np.int32)
        self.device_links = alpha, alpha if lb is la else xp.asarray(lb, dtype=np.int32)

    def _gather(self, c, spin, start, count, out):
        xp, n = self.xp, self.n
        na, nb = c.shape
        out.fill(0.)
        la, lb = self.device_links[spin], self.device_links[1-spin]
        if xp is np:
            buf = out.reshape(n*n, na, count)
            dest = np.arange(na)
            for a, i, j, s in la.transpose(1, 2, 0):
                buf[i*n + a, dest, :] += s[:, None] * c[j, start:start+count]
            dest = np.arange(count)
            for a, i, j, s in lb[start:start+count].transpose(1, 2, 0):
                buf[i*n + a, :, dest] += s[:, None] * c[:, j].T
        else:
            from electrolites.fci_gpu import _t_kernel
            _t_kernel()(((na*count + 255)//256,), (256,),
                        (c, out, np.int32(na), np.int32(nb), np.int32(start),
                         np.int32(count), np.int32(n), la, np.int32(la.shape[1]),
                         lb, np.int32(lb.shape[1])))

    def _buffer(self, spin):
        na, nb = self.ci.shape if spin == 0 else self.ci.shape[::-1]
        return self.xp.empty(self.n**2 * na * min(nb, max(1, self.target // na)))

    def _tiles(self, spin):
        # Large allocations may bypass the memory pool on GPU4PySCF.
        # Each yielded view only lives until the next gather.
        c = self.ci if spin == 0 else self.xp.ascontiguousarray(self.ci.T)
        na, nb = c.shape
        buf = self._buffer(spin)
        block = buf.size // (na * self.n**2)
        for b0 in range(0, nb, block):
            count = min(nb-b0, block)
            self.peak_columns = max(self.peak_columns, na * count)
            out = buf[:self.n**2 * na * count].reshape(self.n**2, na*count)
            self._gather(c, spin, b0, count, out)
            yield out, slice(b0, b0+count)

    def rdm12(self):
        """Spin-summed density matrices, in direct_spin1.make_rdm12 order."""
        xp, n = self.xp, self.n
        dm1, gram = xp.zeros(n*n), xp.zeros((n*n, n*n))
        for t, sl in self._tiles(0):
            dm1 += t @ self.ci[:, sl].ravel()
            gram += t @ t.T
            del t
        dm1 = dm1.reshape(n, n)
        dm2 = gram.reshape((n,)*4).transpose(1, 0, 2, 3)
        for q in range(n):
            dm2[:, q, q, :] -= dm1.T
        return host(dm1), host(dm2)

    def transitions(self, targets):
        """<0|E_pq|J> for each target J. One gather pass for all targets."""
        xp, n = self.xp, self.n
        out = xp.zeros((n*n, len(targets)))
        if targets:
            for t, sl in self._tiles(0):
                ket = xp.stack([xp.asarray(x[:, sl]).ravel() for x in targets])
                out += t @ ket.T
                del t, ket
        return host(out.T.reshape(len(targets), n, n).transpose(0, 2, 1))

    def contracted3(self, rot, active, core, virtual):
        """Contract the exact three-operator products without building a 3-RDM."""
        xp, n = self.xp, self.n
        rot = xp.asarray(rot)

        def group(x, plus, minus):
            x = _rotate3(xp.asarray(x), rot.T)
            return (xp.ascontiguousarray(x.reshape(len(x)*n, n*n)),
                    xp.zeros(x.shape) if plus else None,
                    xp.zeros(x.shape) if minus else None)

        # Only the three active indices of the integrals are back-rotated.
        # The expensive actions stay in the original determinant basis.
        groups = [group(active, True, True), group(core, True, False),
                  group(virtual, False, True)]
        for spin, links in enumerate(self.links):
            if not links.size:
                continue
            maps = [_StringMap(xp, links, n, p) for p in (True, False)]
            work, image = self._buffer(spin), self._buffer(spin)
            for t, sl in self._tiles(spin):
                for g, plus, minus in groups:
                    for start in range(0, len(g), n*n):
                        x = slice(start//n, start//n + n)
                        block = g[start:start + n*n]
                        size = len(block) * t.shape[1]
                        w = work[:size].reshape(len(block), -1)
                        y = image[:size].reshape(w.shape)
                        xp.dot(block, t, out=w)
                        for action, out in zip(maps, (plus, minus)):
                            if out is not None:
                                action(w, sl.stop-sl.start, y)
                                dot = y @ t.T
                                out[x] += dot.reshape(-1, n, n, n)
                                del dot
                        del w, y
                del t
            del work, image
        _, pa, ma = groups[0]
        _, pc, _ = groups[1]
        _, _, mv = groups[2]
        return Contracted3(_rotate3(pa, rot), _rotate3(ma, rot),
                           _rotate3(pc, rot), _rotate3(mv, rot), xp)


class Contracted3:
    """The rank-four tensors needed in place of P3 = <E E E>."""

    def __init__(self, plus, minus, core, virtual, xp):
        self.xp, self.core, self.virtual = xp, core, virtual
        self.active = (plus - minus.swapaxes(0, 1)).transpose(2, 3, 0, 1)
