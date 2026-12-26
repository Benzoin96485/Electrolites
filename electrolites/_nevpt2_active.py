"""Blocked active-space contractions for domain-local FIC-NEVPT2.

Store three six-index tensors. Generate their determinant factors in
columns of the excitation labels. No determinant array has four active
orbital indices. The model metrics and the final projectors remain dense.
"""

from dataclasses import dataclass
from math import ceil, comb

import numpy as np
from pyscf.fci import cistring, direct_spin1

from . import caspt2_gpu as cas
from .mrpt2_ref import FullSpace


@dataclass(frozen=True)
class ActivePlan:
    """Determinant and column counts, peak array estimates in bytes."""

    determinants: int
    bra_columns: int
    ket_columns: int
    workspace_bytes: int
    string_bytes: int
    projection_bytes: int


def _cpu_blocks(n, room):
    """Choose block sizes in units of determinant vectors.

    Four ket families persist during the contraction. Allow another
    four columns per ket for building W and Y. A bra column needs room
    for T, its image under E_sr and gather/scatter temporaries.
    """
    m = n * n
    options = []
    for ket in range(n, m + 1, n):
        bra = min(m, (room - 4 * ket) // 5)
        if 8 * ket > room or bra < 1:
            break
        # Rebuild the bra excitations for each ket block. Prefer fewer
        # repeated E_sr applications, then fewer separate GEMMs.
        nk = ceil(m / ket)
        nb = ceil(m / bra)
        options.append((nk, nk * nb, -ket, -bra))
    if not options:
        return None
    _, _, k, b = min(options)
    return -k, -b


def active_plan(n, ne, memory, backend):
    """Preflight the determinant blocks and the dense model eigensolvers."""
    if not np.isfinite(memory) or memory <= 0:
        raise ValueError("max_memory must be finite and positive")
    if not 1 <= n < 63 or len(ne) != 2 or not all(0 <= x <= n for x in ne):
        raise ValueError("invalid active count for 64-bit determinant strings")
    na, nb = (comb(n, x) for x in ne)
    nd = na * nb
    budget = int(memory * 1e6)
    largest = max(n**3, 2 * n**2, 4)
    # Strings, A/C maps and active metric eigensolves. The latter need
    # scratch arrays for removing null modes and contracting operators.
    projection = 8 * (14 * largest**2 + 3 * n**6 + 4 * n**4)
    if projection > budget:
        raise MemoryError(
            f"FIC active projection needs about {projection/1e6:.2f} MB "
            f"for {n} orbitals, max_memory is {memory} MB"
        )
    if backend == "gpu":
        budget = min(budget, int(cas.STRING_MEMORY * cas._free_bytes()))
        if projection > budget:
            raise MemoryError("FIC active projection exceeds available GPU memory")
    # Six-index results, two-index families of scalar products, a small
    # contraction buffer and fixed vectors (CI, H CI and sigma temporaries).
    resident = 8 * (
        (6 if backend == "gpu" else 3) * n**6 + 8 * n**4 + 4 * n**2 + 10 * nd
    )
    if backend == "gpu" and max(na, nb) < 65536:
        # The GPU sigma build tiles the beta strings. For a highly
        # spin-polarized CAS those tiles can dwarf a single CI vector.
        from gpu4pyscf.fci.direct_spin1 import TILE

        tile = 8 * n * (n + 1) * na * TILE
        # Six full determinant vectors of scratch are already reserved.
        resident += max(0, tile - 8 * 6 * nd)
    room = (budget - resident) // (8 * nd)
    if backend == "gpu":
        blocks = (
            cas._string_blocks(n * n, room, 4, 3, n)
            if room >= max(6 * n, 5 * n + 2)
            else None
        )
    else:
        blocks = _cpu_blocks(n, room)
    if blocks is None:
        raise MemoryError(
            f"FIC active strings for {n} orbitals and {nd} determinants "
            f"exceed the {budget/1e6:.2f} MB array budget"
        )
    ket, bra = blocks
    vectors = (
        max(6 * ket, 5 * ket + 2 * bra)
        if backend == "gpu"
        else max(8 * ket, 4 * ket + 5 * bra)
    )
    workspace = 8 * nd * vectors
    return ActivePlan(nd, bra, ket, workspace, resident + workspace, projection)


def host_strings(ci, h, g, n, ne, plan):
    """Contract spin-free E and H strings over restricted determinants.

    T_pq = E_pq |c>. For each block of the right index kl, form
    V_kl = (T_kl, H T_kl, Y_kl), U_kl = E_kl H |c>, where
    Y_fx = sum_y E_xy sum_wz (wz|fy) T_wz. The six-index tensors
    R[p,q,r,s,k,l] are <E_sr T_pq | V_kl>. Keeping U separately
    makes all strings exact even for a small active-CI residual.
    """
    nd = plan.determinants
    n2 = n * n
    sp = FullSpace(n, ne)
    c = np.asarray(ci, dtype=float).reshape(sp.na, sp.nb)
    h2 = direct_spin1.absorb_h1e(h, g, n, ne, 0.5)
    link = tuple(cistring.gen_linkstr_index(range(n), k, tril=True) for k in ne)

    def apply_h(x):
        return np.asarray(direct_spin1.contract_2e(h2, x, n, ne, link_index=link))

    def excite(x, start, stop, out=None):
        if out is None:
            out = np.empty((stop - start, nd))
        for i in range(start, stop):
            out[i - start] = sp.apply(i // n, i % n, x).ravel()
        return out

    def blocks(width):
        for start in range(0, n2, width):
            yield start, min(start + width, n2)

    hc = apply_h(c)
    integrals = g.reshape(n2, n2)
    six = np.empty((3, n2, n, n, n2))
    four = np.empty((3, n2, n2))
    two = np.empty((2, n2))

    def right(k0, k1):
        k = k1 - k0
        vr = np.empty((3, k, nd))
        t, ht, y = vr
        excite(c, k0, k1, t)
        for a, b in zip(ht, t, strict=True):
            a[:] = apply_h(b.reshape(c.shape)).ravel()
        w = np.zeros((k, nd))
        for i, j in blocks(plan.ket_columns):
            tb = t if i == k0 else excite(c, i, j)
            w += integrals[i:j, k0:k1].T @ tb
            del tb
        y.fill(0.0)
        for j in range(n):
            wj = w[j::n].reshape(-1, sp.na, sp.nb)
            for x in range(n):
                y[x::n] += sp.apply(x, j, wj).reshape(-1, nd)
        return vr, excite(hc, k0, k1)

    for k0, k1 in blocks(plan.ket_columns):
        vr, u = right(k0, k1)
        v = vr.reshape(-1, nd)
        two[0, k0:k1] = vr[0] @ c.ravel()
        two[1, k0:k1] = vr[0] @ hc.ravel()
        for i, j in blocks(plan.bra_columns):
            t = vr[0, i - k0 : j - k0] if k0 <= i and j <= k1 else excite(c, i, j)
            four[0, i:j, k0:k1] = t @ vr[0].T
            four[1, i:j, k0:k1] = t @ vr[1].T
            four[2, i:j, k0:k1] = t @ u.T
            for r in range(n):
                for s in range(n):
                    left = sp.apply(s, r, t.reshape(-1, sp.na, sp.nb)).reshape(-1, nd)
                    six[:, i:j, r, s, k0:k1] = (
                        (v @ left.T).reshape(3, k1 - k0, j - i).transpose(0, 2, 1)
                    )
                    del left
            del t
        del v, u, vr

    t, ht, y = six.reshape((3,) + (n,) * 6)
    return {
        ("E",): two[0].reshape(n, n),
        ("H",): float(c.ravel() @ hc.ravel()),
        ("H", "E"): two[1].reshape(n, n),
        ("E", "E"): cas._pair(four[0], n),
        ("E", "H", "E"): cas._pair(four[1], n),
        ("H", "E", "E"): cas._pair(four[2].T, n),
        ("E", "E", "E"): t.transpose(1, 0, 2, 3, 4, 5),
        ("E", "H", "E", "E"): ht.transpose(5, 4, 3, 2, 0, 1),
        ("E", "E", "Y"): y.transpose(1, 0, 2, 3, 4, 5),
    }
