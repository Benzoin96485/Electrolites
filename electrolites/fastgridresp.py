"""The grid-response Hessian without storing the weights' second derivative (B9).

Every use GPU4PySCF 1.8.1 makes of ``hessian/rks.py:get_d2weight_dAdB`` --
the RKS and UKS ``_get_exc_deriv2_grid_response`` (three times each) and the
VV10 ``_get_enlc_deriv2`` -- is

    d2w = get_d2weight_dAdB(mol, grids, (g0, g1))     # natm^2 * 9 per point
    d2e += contract('ABdDg,g->ABdD', d2w, eps)

which writes ``natm^2 * 9 * ngrids`` doubles per block (520 MB per 4096 points
at 42 atoms), fills the blocks of each point's own atom with 18*natm small
launches, and stops at ~241 atoms on its int32 size assert
(``docs/KERNEL_TARGETS_1.8.1.md`` §11.5).

`d2w_contract` computes the same ``(natm, natm, 3, 3)`` directly: GPU4PySCF's
two kernels, lifted unchanged into ``__device__`` functions by
``codegen/gen_d2w_fused.py``, hand each point's 3x3 block to a wrapper that
multiplies it by ``eps`` and accumulates it -- warp-reduced -- into the plain
term and the two translation-invariance terms (the derivation is at the top
of ``kernels/cuda/mygrid/d2w_fused_wrappers.cu``).  Memory is ``3 natm^2 * 9``
doubles whatever the block, so the int32 wall is gone.

B9b: the kernels still recompute, for every (point, G, H), the O(natm)
sums over cells B -- O(natm^3) per point.  ``d2w_gemm.cu`` does each point's
O(natm) loop once per G (``d2w_pre``), the O(1) rest of the (G, H) block per
pair (``d2w_pair``, upper triangle, a thread per 16 points), and the one
part that couples G and H through B, S_GH = sum_B P_B v_BG v_BH^T, as a
single GEMM over the columns (B, point) whose term is above
``D2W_COLUMN_TOL`` (P_B decays fast away from B: 8 % of the columns remain on
taxol).  Taxol, one block of the exc term: 248 -> 63 ms (launch-blocking
profile); ``FASTGRIDRESP_GEMM=0`` keeps the B9 fused kernels.

B9c: ``_get_vxc_deriv1_grid_response`` loops over atoms with 2-4 small
contractions each; its source is rebuilt with each loop replaced by
:func:`atoms_dfock`, which does batches of atoms as two or three GEMMs
(``FASTGRIDRESP_VXC=0`` keeps the loops).  A batch's intermediates are views
of one growing workspace: as separate CuPy allocations their changing shapes
missed the pool's cache and cost 36 s of cudaMalloc on taxol.

The callers are GPU4PySCF's source with those lines replaced, bound to
their modules.  ``FASTGRIDRESP_OFF=1`` keeps GPU4PySCF's.
``docs/README_fastgridresp.md``.
"""
import ctypes
import functools
import inspect
import os
import re
import textwrap
import types

import numpy as np
import cupy as cp
from cupy import cublas

from ._paths import CUDA_DIR

_OFF = bool(os.environ.get('FASTGRIDRESP_OFF'))
STATS = {'fused': 0, 'stock': 0, 'columns': 0, 'columns_kept': 0,
         'vxc_loops_rewritten': 0, 'vxc_atoms': 0, 'vxc_batches': 0,
         'vxc_ws_allocs': 0}


def stats():
    return dict(STATS)


# The GEMM form (B9b, d2w_gemm.cu) unless FASTGRIDRESP_GEMM=0; its operand
# W is 3 natm x natm x (points of a chunk) doubles, chunked to this size.
# The GEMM keeps the columns whose term has a norm above D2W_COLUMN_TOL
# (FASTGRIDRESP_D2W_TOL; 0 keeps every nonzero column).
_GEMM = os.environ.get('FASTGRIDRESP_GEMM', '1') != '0'
GEMM_CHUNK_BYTES = 512 << 20
D2W_COLUMN_TOL = float(os.environ.get('FASTGRIDRESP_D2W_TOL', '1e-24'))


@functools.lru_cache(maxsize=4)
def _module(device_id):
    d = os.path.join(CUDA_DIR, 'mygrid')
    code = ''.join(open(os.path.join(d, f)).read() for f in
                   ('d2w_fused.cu', 'd2w_fused_wrappers.cu', 'd2w_gemm.cu'))
    return cp.RawModule(code=code, options=('-std=c++17',), backend='nvrtc')


def d2w_contract(mol, grids, grid_range, eps):
    """``contract('ABdDg,g->ABdD', get_d2weight_dAdB(mol, grids, grid_range),
    eps)`` without the intermediate."""
    from gpu4pyscf.hessian.rks import libgdft
    from gpu4pyscf.dft import radi
    from gpu4pyscf.dft.gen_grid import get_C_interface_scheme_id
    from pyscf import lib
    STATS['fused'] += 1
    natm = mol.natm
    atm_coords = cp.asarray(mol.atom_coords(), order='F')
    inv_atom_distance = 1 / cp.linalg.norm(
        atm_coords[:, None, :] - atm_coords[None, :, :], axis=2)
    cp.fill_diagonal(inv_atom_distance, 0)
    if grids.radii_adjust is None:
        a_factor = None
    else:
        assert grids.radii_adjust == radi.treutler_atomic_radii_adjust
        a_factor = radi.get_treutler_fac(mol, grids.atomic_radii)
    scheme_id = get_C_interface_scheme_id(grids.becke_scheme)
    scheme = {100: 'becke', 101: 'stratmann'}[scheme_id]
    ra = '_ra' if a_factor is not None else ''
    mod = _module(cp.cuda.Device().id)
    a_ptr = (lib.c_null_ptr() if a_factor is None
             else ctypes.cast(a_factor.data.ptr, ctypes.c_void_p))
    a_arg = a_factor if a_factor is not None else cp.zeros(1)
    P = cp.zeros((natm, natm, 9))
    U = cp.zeros((natm, natm, 9))
    V = cp.zeros((natm, natm, 9))
    eps = cp.ascontiguousarray(cp.asarray(eps, dtype=np.float64))
    g0, g1 = grid_range
    if _GEMM:
        chunk = min(g1 - g0,
                    max(64, int(GEMM_CHUNK_BYTES // (24 * natm * natm))))
        S = cp.zeros((3 * natm, 3 * natm))
        wbuf = cp.empty(3 * natm * natm * chunk)
    else:
        chunk = g1 - g0
    for c0 in range(g0, g1, chunk):
        c1 = min(c0 + chunk, g1)
        ngrids = c1 - c0
        coords = cp.asfortranarray(cp.asarray(grids.coords)[c0:c1])
        qw = cp.ascontiguousarray(cp.asarray(grids.quadrature_weights)[c0:c1])
        atm_idx = cp.ascontiguousarray(
            cp.asarray(grids.atm_idx)[c0:c1]).astype(np.int32)
        Ar = cp.linalg.norm(atm_coords[:, None, :] - coords[None, :, :], axis=2)
        Ar = cp.ascontiguousarray(Ar)
        PB = cp.zeros((natm, ngrids))
        libgdft.GDFTbecke_eval_PB(
            ctypes.cast(PB.data.ptr, ctypes.c_void_p), a_ptr,
            ctypes.cast(inv_atom_distance.data.ptr, ctypes.c_void_p),
            ctypes.cast(Ar.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(natm), ctypes.c_int(scheme_id))
        sPB = PB.sum(axis=0)
        inv_sPB = cp.zeros(ngrids)
        nz = sPB > 1e-14
        inv_sPB[nz] = 1. / sPB[nz]
        e = eps[c0 - g0:c1 - g0]
        geo = (coords, qw, atm_coords, a_arg, inv_atom_distance, atm_idx, Ar,
               PB, inv_sPB, np.int32(ngrids), np.int32(natm))
        if not _GEMM:
            mod.get_function('d2w_offdiag_' + scheme + ra)(
                ((ngrids + 15) // 16, (natm + 3) // 4, (natm + 3) // 4),
                (16, 4, 4), (P, U, V, e) + geo)
            mod.get_function('d2w_diag_' + scheme + ra)(
                ((ngrids + 63) // 64, (natm + 3) // 4), (64, 4),
                (P, U, V, e) + geo)
            continue
        Wt = wbuf[:3 * natm * natm * ngrids].reshape(3 * natm, natm * ngrids)
        Tt = cp.empty((3 * natm, ngrids))
        Ut = cp.empty((3 * natm, ngrids))
        VAt = cp.empty((3 * natm, ngrids))
        mod.get_function('d2w_pre_' + scheme + ra)(
            ((ngrids + 63) // 64, (natm + 3) // 4), (64, 4),
            (P, U, V, e, Wt, Tt, Ut, VAt) + geo)
        mod.get_function('d2w_pair_' + scheme + ra)(
            ((ngrids + 255) // 256, (natm + 3) // 4, (natm + 3) // 4),
            (16, 4, 4), (P, U, V, e, Tt, Ut, VAt) + geo)
        del Tt, Ut, VAt
        colw = cp.empty(natm * ngrids)
        mod.get_function('d2w_fix_columns')(
            ((natm * ngrids + 255) // 256,), (256,),
            (Wt, colw, e, qw, atm_idx, PB, inv_sPB, np.int32(ngrids),
             np.int32(natm)))
        # sum_r c_r W_r^T W_r over the columns that matter
        keep = cp.nonzero(colw > D2W_COLUMN_TOL)[0]
        STATS['columns'] += colw.size
        STATS['columns_kept'] += keep.size
        if keep.size:
            Wk = Wt[:, keep]
            r = keep % ngrids
            c = -(e[r] * qw[r] * PB[atm_idx[r], r] * inv_sPB[r] ** 2)
            cublas.gemm('N', 'T', Wk, Wk * c, out=S, alpha=1.0, beta=1.0)
            del Wk, r, c
        del colw, keep
    out = P - U - V
    idx = cp.arange(natm)
    out[idx, idx] += U.sum(axis=0)
    out = out.reshape(natm, natm, 3, 3)
    if _GEMM:
        del wbuf
        out += S.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
    return out


def _fused(mol, grids, grid_range, eps):
    g0, g1 = grid_range
    if len(eps) != g1 - g0:          # a caller masked eps: keep its algebra
        from gpu4pyscf.hessian.rks import get_d2weight_dAdB
        from gpu4pyscf.lib.cupy_helper import contract
        STATS['stock'] += 1
        return contract('ABdDg,g->ABdD',
                        get_d2weight_dAdB(mol, grids, grid_range), eps)
    return d2w_contract(mol, grids, grid_range, eps)


_PAIR = re.compile(
    r"( +)d2w_dAdB = get_d2weight_dAdB\(_sorted_mol, grids, \(g0,g1\)\)\n"
    r" +d2e \+= contract\(\"ABdDg,g->ABdD\", d2w_dAdB, epsilon\)\n"
    r" +del d2w_dAdB, epsilon\n")
_VV10 = re.compile(
    r"( +)d2w_dAdB = get_d2weight_dAdB\(_sorted_mol, grids, \(g0_full, g1_full\)\)\n"
    r" +d2w_dAdB = d2w_dAdB\[:, :, :, :, rho_nonzero_mask\[g0_full : g1_full\]\]\n"
    r" +g1_nonzero = g0_nonzero \+ d2w_dAdB\.shape\[4\]\n"
    r" +d2e \+= contract\(\"ABdDg,g->ABdD\", d2w_dAdB, (rho_i\[g0_nonzero : g1_nonzero\] \* \(beta \+ E_i\[g0_nonzero : g1_nonzero\]\))\)\n")


def _rebuild(fn, mod):
    src = textwrap.dedent(inspect.getsource(fn))
    src, n1 = _PAIR.subn(
        r"\1d2e += _fastgr_d2w(_sorted_mol, grids, (g0,g1), epsilon)\n"
        r"\1del epsilon\n", src)
    src, n2 = _VV10.subn(
        r"\1_fastgr_mask = rho_nonzero_mask[g0_full : g1_full]\n"
        r"\1g1_nonzero = g0_nonzero + int(_fastgr_mask.sum())\n"
        r"\1_fastgr_eps = cupy.zeros(g1_full - g0_full)\n"
        r"\1_fastgr_eps[_fastgr_mask] = \2\n"
        r"\1d2e += _fastgr_d2w(_sorted_mol, grids, (g0_full, g1_full), "
        r"_fastgr_eps)\n", src)
    if n1 + n2 == 0 or 'get_d2weight_dAdB(' in src:
        return None
    ns = {}
    exec(compile(src, mod.__file__ + ' (fastgridresp)', 'exec'), ns)
    f = ns[fn.__name__]
    g = types.FunctionType(f.__code__, mod.__dict__, f.__name__,
                           f.__defaults__, f.__closure__)
    g.__kwdefaults__ = f.__kwdefaults__
    return g



# ---------------------------------------------------------------------------
# B9c: the per-atom loop of _get_vxc_deriv1_grid_response, batched
# ---------------------------------------------------------------------------

# atoms per batch: the largest intermediate of a batch stays under this
VXC_BATCH_BYTES = 1 << 30
_VXC = os.environ.get('FASTGRIDRESP_VXC', '1') != '0'


class _Workspace:
    """One flat float64 buffer that a batch's intermediates are views of.
    The batches of one call (and the grid blocks) have different shapes;
    allocating each intermediate from CuPy's pool missed its cache and went
    to cudaMalloc ~17 times a block on taxol (36 s of 88 s), so the
    intermediates are carved out of this buffer instead.  It only grows
    (by 25 %), and :func:`release_workspace` drops it at the end of the
    caller."""
    buf = None

    def reserve(self, need):
        if self.buf is None or self.buf.size < need:
            self.buf = None
            self.buf = cp.empty(int(need * 1.25) + 1, dtype=np.float64)
            STATS['vxc_ws_allocs'] += 1

    def views(self, *shapes):
        sizes = [int(np.prod(sh)) for sh in shapes]
        self.reserve(sum(sizes))
        out, off = [], 0
        for sh, n in zip(shapes, sizes):
            out.append(self.buf[off:off + n].reshape(sh))
            off += n
        return out


_WS = _Workspace()


def release_workspace():
    _WS.buf = None


def atoms_dfock(out, pref, aox, mo0, mu=None, dmo=None, dmu=None):
    """GPU4PySCF's ``for i_atom in range(natm)`` loop of the grid-response
    Fock derivative for one spin, over batches of atoms:

        out[A,d,p,j] += sum_g (sum_x aox[x,p,g] pref[A,d,x,g]) mo0[g,j]
                      + sum_g mu[p,g] sum_x pref[A,d,1+x,g] dmo[x,j,g]   (GGA)
                      + 1/2 sum_xg dmu[x,p,g] pref[A,d,4,g] dmo[x,j,g]   (tau)

    pref is (natm, 3, nx', ng); atoms whose slice is all zero are skipped.
    Each batch is two or three GEMMs instead of 2-4 contractions per atom;
    its intermediates are views of one workspace (:class:`_Workspace`)."""
    from gpu4pyscf.lib.cupy_helper import contract
    import cupyx
    natm, _, nxp, ng = pref.shape
    nx = aox.shape[0]
    nao, nocc = aox.shape[1], mo0.shape[1]
    STATS['vxc_atoms'] += natm
    live = (pref.max(axis=(1, 2, 3)) != 0) | (pref.min(axis=(1, 2, 3)) != 0)
    atoms = cp.nonzero(live)[0]
    na = int(atoms.size)
    if na == 0:
        return out
    tau = dmu is not None
    # float64 elements per atom: pa, f, then m1 or (n2 | t3, g) in m1's place
    per_atom = 3 * (nxp * ng + nao * nocc
                    + max(nao * ng, (1 + 2 * tau) * ng * nocc + nao * nocc))
    k = min(na, max(1, int(VXC_BATCH_BYTES // (8 * per_atom))))
    _WS.reserve(k * per_atom)
    dmu2 = None
    if tau:                   # (nao, 3 ng): the tau term as one GEMM
        dmu2 = cp.ascontiguousarray(dmu.transpose(1, 0, 2)).reshape(nao, 3 * ng)
    for i in range(0, na, k):
        a = atoms[i:i + k]
        n = int(a.size)
        STATS['vxc_batches'] += 1
        pa, f, m1 = _WS.views((n, 3, nxp, ng), (n, 3, nao, nocc), (n, 3, nao, ng))
        cp.take(pref, a, axis=0, out=pa)
        contract('xpg,adxg->adpg', aox, pa[:, :, :nx], out=m1)
        cp.matmul(m1.reshape(n * 3 * nao, ng), mo0, out=f.reshape(n * 3 * nao, nocc))
        if dmo is not None:
            # m1's space is free again: n2 / t3 and the GEMM result reuse it
            n2, g = _WS.views((n, 3, nxp, ng), (n, 3, nao, nocc),
                              (ng, n, 3, nocc), (nao, n, 3, nocc))[2:]
            contract('adxg,xjg->gadj', pa[:, :, 1:4], dmo, out=n2)
            cp.matmul(mu, n2.reshape(ng, n * 3 * nocc), out=g.reshape(nao, n * 3 * nocc))
            f += g.transpose(1, 2, 0, 3)
            if dmu2 is not None:
                t3, g = _WS.views((n, 3, nxp, ng), (n, 3, nao, nocc),
                                  (3, ng, n, 3, nocc), (nao, n, 3, nocc))[2:]
                contract('adg,xjg->xgadj', pa[:, :, 4], dmo, out=t3)
                cp.matmul(dmu2, t3.reshape(3 * ng, n * 3 * nocc),
                          out=g.reshape(nao, n * 3 * nocc))
                g *= 0.5
                f += g.transpose(1, 2, 0, 3)
        cupyx.scatter_add(out, a, f)
    return out


_LOOP = re.compile(r"^(?P<ind> +)for i_atom in range\(natm\):[^\n]*\n"
                   r"(?:(?P=ind) {4}[^\n]*\n)+", re.M)


def _loop_call(m):
    """The atoms_dfock calls for one per-atom loop of
    _get_vxc_deriv1_grid_response, or the loop itself if it is not one."""
    ind, body = m.group('ind'), m.group(0)
    uks = 'dFock_sparse_ao_occa' in body
    if 'prefactor_with_nu_mocc' in body:
        kind = 'lda'
    elif 'mu_on_right_term' in body:
        kind = 'mgga' if 'tau_term' in body else 'gga'
    else:
        return body
    calls = []
    for spin, sfx in ((0, 'a'), (1, 'b')) if uks else ((None, ''),):
        out = 'dFock_sparse_ao_occ' + sfx
        if kind == 'lda':
            pref = ('mu_nu_term_prefactor[:, :, %d, None, :]' % spin if uks
                    else 'mu_nu_term_prefactor[:, :, None, :]')
            calls.append(f'_fastgr_atoms({out}, {pref}, mu[None], mu_mocc{sfx})')
        else:
            pref = ('mu_nu_term_prefactor[:, :, %d]' % spin if uks
                    else 'mu_nu_term_prefactor')
            tail = ', dmu_dr' if kind == 'mgga' else ''
            calls.append(f'_fastgr_atoms({out}, {pref}, ao[0:4], mu_mocc{sfx}, '
                         f'mu, dmudr_mocc{sfx}{tail})')
    STATS['vxc_loops_rewritten'] += 1
    return ''.join(ind + c + '\n' for c in calls)


def _rebuild_vxc(fn, mod):
    src = textwrap.dedent(inspect.getsource(fn))
    before = STATS['vxc_loops_rewritten']
    src = _LOOP.sub(_loop_call, src)
    if STATS['vxc_loops_rewritten'] - before < 3:     # LDA, GGA, MGGA
        return None
    ns = {}
    exec(compile(src, mod.__file__ + ' (fastgridresp)', 'exec'), ns)
    f = ns[fn.__name__]
    g = types.FunctionType(f.__code__, mod.__dict__, f.__name__,
                           f.__defaults__, f.__closure__)
    g.__kwdefaults__ = f.__kwdefaults__

    @functools.wraps(fn)
    def caller(*args, **kwargs):
        try:
            return g(*args, **kwargs)
        finally:
            release_workspace()
    return caller


_PATCHED = False


def apply_patch():
    global _PATCHED
    if _PATCHED or _OFF:
        return
    from gpu4pyscf.hessian import rks as HR, uks as HU
    for mod, names in ((HR, ('_get_exc_deriv2_grid_response',
                             '_get_enlc_deriv2')),
                       (HU, ('_get_exc_deriv2_grid_response',))):
        mod._fastgr_d2w = _fused
        for name in names:
            new = _rebuild(getattr(mod, name), mod)
            if new is not None:
                setattr(mod, name + '_orig', getattr(mod, name))
                setattr(mod, name, new)
        name = '_get_vxc_deriv1_grid_response'
        if _VXC and hasattr(mod, name):
            mod._fastgr_atoms = atoms_dfock
            new = _rebuild_vxc(getattr(mod, name), mod)
            if new is not None:
                setattr(mod, name + '_orig', getattr(mod, name))
                setattr(mod, name, new)
    _PATCHED = True


apply_patch()
