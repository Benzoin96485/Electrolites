"""Device-resident MR-EOM pair action and Davidson subspace. Optional CuPy."""

from ._mr_eom_direct import _davidson, _subspace


def _budget(op, u, roots):
    """Bound resident maps and the largest action / eigensolver work arrays."""
    width, space = _subspace(u.shape[1], roots)
    slots = 0 if op.links is None else op.links.shape[1]
    if max(slots, u.nnz, 0 if op.links is None else op.links.nnz) >= 2**31:
        raise MemoryError("MR-EOM CuPy sparse indices require fewer than 2^31 entries")
    return (
        2 * op.nbytes
        + 4 * slots
        + 32 * u.nnz
        + 32 * op.size
        + 8 * (4 * slots * width + op.size * (4 * space + 30 * width) + 8 * space**2)
    )


class _Action:
    """Transfer both directions of each sparse map once and keep all pair blocks."""

    def __init__(self, op, projector):
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix

        def maps(a):
            # The removal matrix has one link per pair. Sorting on the host
            # avoids canonicalization on the device during each iteration.
            a = a.sorted_indices()
            return csr_matrix(a), csr_matrix(a.T.tocsr())

        self.u, self.ut = maps(projector)
        self.blocks = [(start, n, cp.asarray(k)) for start, n, k in op.blocks]
        self.cp = cp
        if op.links is None:
            self.one = cp.asarray(op.one)
        else:
            self.link, self.back = maps(op.links)

    def __call__(self, x):
        det = self.u @ x
        if not self.blocks:
            return self.ut @ (self.one @ det)
        # CuPy sparse products can return a Fortran-contiguous array.
        # Reshape must refer to the live storage for the slice update.
        work = self.cp.ascontiguousarray(self.back @ det)
        for start, count, k in self.blocks:
            block = work[start : start + count * len(k)].reshape(len(k), -1)
            block[:] = k @ block
        return self.ut @ (self.link @ work)


def solve(op, u, diagonal, roots, tol, max_cycle):
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError("ci_solver='direct-cuda' requires CuPy and CUDA") from exc

    need = _budget(op, u, roots)
    pool = cp.get_default_memory_pool()
    free = int(cp.cuda.runtime.memGetInfo()[0]) + pool.free_bytes()
    if pool.get_limit():
        free = min(free, pool.get_limit() - pool.used_bytes())
    if need > free:
        raise MemoryError(
            f"Direct CI needs about {need/1e6:.1f} MB of CUDA arrays, {free/1e6:.1f} MB available"
        )
    try:
        action = _Action(op, u)
        return _davidson(action, diagonal, roots, tol, max_cycle, xp=cp)
    except cp.cuda.memory.OutOfMemoryError as exc:
        raise MemoryError("MR-EOM direct CI ran out of CUDA memory") from exc
