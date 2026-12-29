"""Shared spin-string primitives for CCSDTQ and DFT/MRCI."""
from concurrent.futures import ThreadPoolExecutor

from pyscf import lib

try:
    from numba import njit, types
    from numba.extending import intrinsic
except ImportError as err:
    raise ImportError('compiled determinant kernels require numba') from err

_jit = njit(nogil=True, cache=True)


# ----------------------------------------------------------------- bit strings
@intrinsic
def _pop(typingctx, x):
    def gen(context, builder, sig, args):
        return builder.ctpop(args[0])
    return types.int64(types.int64), gen


@intrinsic
def _ctz(typingctx, x):
    def gen(context, builder, sig, args):
        from llvmlite import ir
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))
    return types.int64(types.int64), gen


@_jit
def _bits(s, out):
    n = 0
    while s:
        out[n] = _ctz(s)
        s &= s-1
        n += 1
    return n


@_jit
def _sgn(s, p, q):
    """Sign of p+ q on the string s (p and q differ)."""
    lo, hi = min(p, q), max(p, q)
    return 1.-2.*(_pop(s & ((1 << hi)-(1 << (lo+1)))) & 1)


@_jit
def _search(x, lo, hi, v):
    """Index of v in the sorted x[lo:hi], or -1."""
    end = hi
    while lo < hi:
        m = (lo+hi) >> 1
        if x[m] < v:
            lo = m+1
        else:
            hi = m
    return lo if lo < end and x[lo] == v else -1


def _threads(fn, jobs):
    """fn(*job) for all jobs in lib.num_threads() threads (GIL-free kernels)."""
    jobs = list(jobs)
    if len(jobs) == 1 or lib.num_threads() == 1:
        return [fn(*j) for j in jobs]
    with ThreadPoolExecutor(min(len(jobs), lib.num_threads())) as pool:
        return list(pool.map(lambda j: fn(*j), jobs))
