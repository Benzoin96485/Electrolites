"""Seminumerical (chain-of-spheres) exchange with density-fitted Coulomb,
RIJCOSX, for GPU4PySCF, and its analytic nuclear gradient (roadmap A01).

See ``docs/M6_COSX.md`` for the equations.  In short, with the fitted orbitals
``X = P^T phi``, ``P = (1 + Sn^-1 S)/2`` (Sn is the overlap on the grid)::

    F_n(g) = sum_l D_ln X_l(g)
    G_m(g) = sum_n A_mn(g) F_n(g),   A_mn(g) = (m| v(|r - g|) |n)
    K_mn   = sym sum_g w_g X_m(g) G_n(g)

For the default symmetric fit the derivative of tr(D K[D]) is 2 K.
This is the formulation of PySCF SGX with pjs=True.  The alternative
fit_ovlp='variational' preserves the one-sided energy exactly while using
the self-adjoint part of its K in SCF. See docs/M6_COSX_AUDIT.md.

    from electrolites.cosx import cosx
    mf = cosx(mol.RKS(xc='wb97x').to_gpu()).run()
    g = mf.nuc_grad_method().kernel()
"""
import ctypes
import functools
import math
import os

import numpy as np
from pyscf import lib
from pyscf.gto.mole import ANG_OF, ATOM_OF, NPRIM_OF, PTR_COEFF, PTR_EXP, cart2sph

from ._cosx_common import (check_level, check_relative, check_tol, cosx_grids,
                           densities, fit_mode, get_grid, operators,
                           positive_int, weight_response)
from ._cosx_cpu import HostExchange, cpu_cosx
from ._paths import CUDA_DIR, DATA_DIR

__all__ = ['cosx', 'Exchange', 'HostExchange', 'cosx_grids', 'energy_on_grid',
           'exchange_factors', 'tile_order']

NPT = 64                        # grid points per tile, cosx.cu
LMAX = 4
AO_BLOCK = 4096                 # points per AO evaluation and GEMM
AO_CUT = 1e-10                  # sqrt(w) |phi| below this is dropped


# ------------------------------------------------------------------ grids
def tile_order(coords, size=NPT):
    """A permutation that splits points into compact tiles of ``size``
    neighbours, by recursive bisection along the longest box edge."""
    size = positive_int(size, 'tile size')
    order = np.arange(len(coords))
    todo, done = [(0, len(coords))], np.empty_like(order)
    while todo:
        p0, p1 = todo.pop()
        idx = order[p0:p1]
        if p1 - p0 <= size:
            done[p0:p1] = idx
            continue
        x = coords[idx]
        axis = np.argmax(np.ptp(x, axis=0))
        half = ((p1 - p0 + size - 1) // size + 1) // 2 * size
        order[p0:p1] = idx[np.argpartition(x[:, axis], half - 1)] \
            if half < p1 - p0 else idx
        todo += [(p0, p0 + half), (p0 + half, p1)]
    return done


# ------------------------------------------------------------ device code
class _Args(ctypes.Structure):
    _fields_ = ([(n, ctypes.c_void_p) for n in (
        'tab', 'coords', 'tiles', 'si', 'sj', 'pairs', 'prims', 'fmi', 'fmj',
        'fi', 'fj', 'gi', 'gj', 'ei', 'ej', 'eg', 'nptr', 'nbr')]
        + [(n, ctypes.c_double) for n in ('kfull', 'klr', 'omega', 'tol')]
        + [(n, ctypes.c_int) for n in (
            'nish', 'njsh', 'npts', 'ntile', 'ldi', 'ldj')])


def _group_size(lj, ndm):
    """Ket shells per block: F and G of the group take at most ~9 kB."""
    return max(1, 9 // (ndm * (lj + 1) * (lj + 2) // 2))


@functools.lru_cache(maxsize=256)
def _kernel(li, lj, ndm, two_ops, name, device_id):
    import cupy as cp
    with open(os.path.join(CUDA_DIR, 'cosx', 'cosx.cu')) as f:
        src = f.read()
    mod = cp.RawModule(code=src, backend='nvrtc', options=(
        '-std=c++17', f'-DLI={li}', f'-DLJ={lj}', f'-DNDM={ndm}',
        f'-DNJ={_group_size(lj, ndm)}', f'-DTWO_OPS={int(two_ops)}'))
    return mod.get_function(name)


@functools.lru_cache(maxsize=8)
def _rys_table(device_id):
    import cupy as cp
    d = np.load(os.path.join(DATA_DIR, 'rys_roots_dat.npz'))
    names = ('ROOT_SMALLX_R0', 'ROOT_SMALLX_R1', 'ROOT_SMALLX_W0',
             'ROOT_SMALLX_W1', 'ROOT_LARGEX_R_DATA', 'ROOT_LARGEX_W_DATA',
             'ROOT_RW_DATA')
    parts = [np.asarray(d[n], dtype=np.float64).ravel() for n in names]
    if any(p.size != 55 for p in parts[:6]):
        raise RuntimeError('unexpected Rys table layout')
    return cp.asarray(np.concatenate(parts))


def _pair_bounds(xp, li, lj, a, p, ra, rb):
    """Upper bounds of |A_ij(g)| for one primitive pair without its prefactor.

    |x^i y^j z^k| <= r^l, so the product is below the spherical density
    (|PA| + r)^li (|PB| + r)^lj exp(-p r^2) about P, whose potential is at most
    v0 (its value at P) and at most q/R."""
    v0 = q = 0.
    for m in range(li + 1):
        for n in range(lj + 1):
            c = (4 * math.pi * math.comb(li, m) * math.comb(lj, n)
                 * ra**(li - m) * rb**(lj - n))
            k = m + n
            v0 = v0 + c * math.gamma(k / 2 + 1) / 2 * p**(-(k / 2 + 1))
            q = q + c * math.gamma(k / 2 + 1.5) / 2 * p**(-(k / 2 + 1.5))
    return v0, q


class Exchange:
    """Seminumerical K, and the derivative of tr(D K[D]), on one grid.

    ``tol`` is the screening threshold: a shell pair is skipped on a tile when
    an estimate based on its primitive potential bound and max_g w |phi| |F|
    is below it. With relative_tol=True small matrices are normalized before
    screening. This keeps the K error proportional to the density increment.
    The one-sided mode is provided for fixed-density diagnostics only."""

    def __init__(self, mol, level=2, tol=1e-12, fit_ovlp=True, grids=None,
                 relative_tol=False):
        import cupy as cp
        from gpu4pyscf.dft.numint import _GDFTOpt
        if mol.has_ecp_soc() or hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('COSX needs a scalar molecular Hamiltonian')
        self.mol, self.level, self.tol = mol, level, check_tol(tol, 'tol')
        self.mode = fit_mode(fit_ovlp)
        self.fit_ovlp = self.mode != 'none'
        self.relative_tol = check_relative(relative_tol)
        self.opt = _GDFTOpt.from_mol(mol)
        smol = self.smol = self.opt._sorted_mol
        self.ls = smol._bas[:, ANG_OF]
        if self.ls.max() > LMAX:
            raise NotImplementedError(f'COSX on the GPU supports l <= {LMAX}')
        coords, weights, atm, self.grids = get_grid(mol, level, grids, self.fit_ovlp)
        idx = tile_order(coords)
        npad = -len(idx) % NPT
        idx = np.append(idx, np.repeat(idx[-1:], npad))
        self.coords, self.atm_idx = coords[idx], atm[idx]
        self.weights = weights[idx]
        self.weights[len(idx) - npad:] = 0
        self.npts = len(idx)
        t = self.coords.reshape(-1, NPT, 3)
        cen = .5 * (t.max(axis=1) + t.min(axis=1))
        rad = np.linalg.norm(t - cen[:, None], axis=2).max(axis=1)
        self.tiles = cp.asarray(np.column_stack((cen, rad)))
        self.w = cp.asarray(self.weights)
        self._setup_shells(cp)
        self._pairs = {}
        self._ao = {}
        self.proj = None
        self._fit()

    # ---------------------------------------------------------- basis data
    def _setup_shells(self, cp):
        smol, env = self.smol, self.smol._env
        coords = smol.atom_coords()
        ao_loc = smol.ao_loc_nr()
        self.groups = {}
        for ang in np.unique(self.ls):
            ang = int(ang)
            shls = np.where(self.ls == ang)[0]
            if np.any(np.diff(shls) != 1):
                raise RuntimeError('shells are not sorted by angular momentum')
            s, a, c = [], [], []
            fac = (.282094791773878143, .488602511902919921)[ang] if ang < 2 else 1.
            for k, ib in enumerate(smol._bas[shls]):
                n = ib[NPRIM_OF]
                s += [k] * n
                a.append(env[ib[PTR_EXP]:ib[PTR_EXP] + n])
                c.append(env[ib[PTR_COEFF]:ib[PTR_COEFF] + n] * fac)
            atm = smol._bas[shls, ATOM_OF]
            self.groups[ang] = dict(
                nsh=len(shls), atm=atm, xyz=cp.asarray(coords[atm]),
                ish=cp.asarray(np.array(s)), a=cp.asarray(np.hstack(a)),
                c=cp.asarray(np.hstack(c)),
                ao=(int(ao_loc[shls[0]]), int(ao_loc[shls[-1] + 1])),
                c2s=None if smol.cart or ang < 2 else cp.asarray(
                    cart2sph(ang, normalized='sp')))

    def _pair_data(self, li, lj, deriv):
        """(pairs, prims) device tables of one class; see cosx.cu."""
        import cupy as cp
        key = li, lj, deriv
        if key in self._pairs:
            return self._pairs[key]
        gi, gj = self.groups[li], self.groups[lj]
        ni, nj = gi['nsh'], gj['nsh']
        cut = self.tol * 1e-3
        r2 = ((gi['xyz'][:, None] - gj['xyz'])**2).sum(axis=2)
        cols = []
        for i0, i1 in lib.prange(0, len(gi['a']), 2048):
            ish, jsh = gi['ish'][i0:i1, None], gj['ish'][None]
            a, b = gi['a'][i0:i1, None], gj['a'][None]
            p, d2 = a + b, r2[ish, jsh]
            c = gi['c'][i0:i1, None] * gj['c'][None] * cp.exp(-a * b / p * d2)
            d = cp.sqrt(d2)
            v0, q = _pair_bounds(cp, li, lj, a, p, b / p * d, a / p * d)
            f = abs(c)
            if deriv:
                f = f * 2 * (cp.sqrt(a) + cp.sqrt(b)) * (li + lj + 1)
            v0, q = v0 * f, q * f
            ok = v0 > cut
            if li == lj:
                ok &= ish >= jsh
            m, n = cp.nonzero(ok)
            i, j = gi['ish'][i0 + m], gj['ish'][n]
            a, b, p = a[m, 0], b[0, n], p[m, n]
            xyz = (a[:, None] * gi['xyz'][i] + b[:, None] * gj['xyz'][j]) / p[:, None]
            cols.append(cp.column_stack((
                p, xyz, c[m, n] * 2 * math.pi / p, v0[m, n], a, q[m, n],
                (i * nj + j).astype(np.float64))))
        t = cp.concatenate(cols)
        pid = t[:, 8].astype(np.int64)
        order = cp.lexsort(cp.stack((-t[:, 5], pid)))
        t, pid = t[order], pid[order]
        num = cp.bincount(pid, minlength=ni * nj)
        tab = cp.empty((ni * nj, 4), dtype=np.int32)
        ftab = tab.view(np.float32)
        up = 1 + 1e-5
        ftab[:, 0] = cp.bincount(pid, weights=t[:, 5], minlength=ni * nj) * up
        ftab[:, 1] = cp.bincount(pid, weights=t[:, 7], minlength=ni * nj) * up
        tab[:, 2] = cp.cumsum(num) - num
        tab[:, 3] = num
        self._pairs[key] = tab, cp.ascontiguousarray(t[:, :8])
        return self._pairs[key]

    def _neighbours(self, li, lj, deriv, nj):
        """(offsets, bra shells) of each group of nj ket shells."""
        import cupy as cp
        key = li, lj, deriv, nj
        if key not in self._pairs:
            num = self._pair_data(li, lj, deriv)[0][:, 3]
            num = num.reshape(self.groups[li]['nsh'], self.groups[lj]['nsh'])
            hit = cp.add.reduceat(num, cp.arange(0, num.shape[1], nj), axis=1) > 0
            grp, bra = cp.nonzero(hit.T)
            ptr = cp.zeros(len(hit.T) + 1, dtype=np.int32)
            ptr[1:] = cp.cumsum(hit.sum(axis=0))
            self._pairs[key] = ptr, bra.astype(np.int32)
        return self._pairs[key]

    # ------------------------------------------------------- AOs on the grid
    def _eval_ao(self, p0, p1, deriv=0):
        """(phi[idx], idx) in the sorted AO order, idx the AOs that matter."""
        import cupy as cp
        from gpu4pyscf.dft.numint import eval_ao
        xyz = cp.asarray(self.coords[p0:p1])
        ao = eval_ao(self.smol, xyz, deriv=deriv, gdftopt=self.opt,
                     transpose=False)
        big = abs(ao) if deriv == 0 else abs(ao).max(axis=0)
        big = (big * cp.sqrt(self.w[p0:p1])).max(axis=1)
        idx = cp.nonzero(big > AO_CUT)[0]
        return ao[..., idx, :], idx

    def _fit(self):
        """P = (1 + Sn^-1 S)/2."""
        import cupy as cp
        nao = self.smol.nao
        self.sn = None
        if not self.fit_ovlp:
            return
        sn = cp.zeros((nao, nao))
        for p0, p1 in lib.prange(0, self.npts, AO_BLOCK):
            ao, idx = self._eval_ao(p0, p1)
            sn[idx[:, None], idx] += (ao * self.w[p0:p1]) @ ao.T
        self.sn = sn = .5 * (sn + sn.T)
        s = self.ovlp = self.opt.sort_orbitals(
            cp.asarray(self.mol.intor_symmetric('int1e_ovlp')), axis=[0, 1])
        import cupyx
        with cupyx.errstate(linalg='raise'):
            self.sns = cp.linalg.solve(sn, s)
        if not cp.isfinite(self.sns).all():
            raise np.linalg.LinAlgError('COSX numerical overlap is singular')
        self.proj = .5 * (self.sns + cp.eye(nao))
        if self.mode in ('variational', 'one-sided'):
            self.delta = self.proj - cp.eye(nao)

    def fit_error(self):
        """max |Sn - S|, a cheap check of the grid."""
        return float(abs(self.sn - self.ovlp).max()) if self.fit_ovlp else None

    # ---------------------------------------------------------- integrals
    def _to_cart(self, f, ang):
        g = self.groups[ang]
        n, _, npt = f.shape
        f = f[:, g['ao'][0]:g['ao'][1]]
        if g['c2s'] is None:
            return f.copy()
        import cupy as cp
        nc, ns = g['c2s'].shape
        f = f.reshape(n, g['nsh'], ns, npt)
        return cp.matmul(g['c2s'], f).reshape(n, g['nsh'] * nc, npt)

    def _from_cart(self, out, x, ang):
        g = self.groups[ang]
        o = out[:, g['ao'][0]:g['ao'][1]]
        if g['c2s'] is None:
            o[:] = x
            return
        import cupy as cp
        nc, ns = g['c2s'].shape
        x = x.reshape(len(x), g['nsh'], nc, -1)
        o[:] = cp.matmul(g['c2s'].T, x).reshape(o.shape)

    def _shell_max(self, x, ang):
        """max |x| over a shell's functions, a tile and the densities."""
        g = self.groups[ang]
        import cupy as cp
        n, m, npt = x.shape
        y = cp.maximum(x.max(axis=0), -x.min(axis=0)) if n > 1 else abs(x[0])
        return y.reshape(g['nsh'], m // g['nsh'], npt // NPT, NPT).max(
            axis=(1, 3)).astype(np.float32)

    def _run(self, name, ndm, p0, p1, fc, fm, ops, out, tol):
        import cupy as cp
        kfull, klr, omega = ops
        dev = cp.cuda.Device().id
        npts, ntile = p1 - p0, (p1 - p0) // NPT
        xyz = cp.asarray(self.coords[p0:p1].T, order='C')
        tiles = self.tiles[p0 // NPT:p1 // NPT]
        tiles = cp.ascontiguousarray(tiles)
        ls = sorted(self.groups)
        for li in ls:
            for lj in ls:
                if lj > li:
                    continue
                gi, gj = self.groups[li], self.groups[lj]
                pairs, prims = self._pair_data(li, lj, name == 'cosx_grad')
                if len(prims) == 0:
                    continue
                a = _Args()
                a.tab = _rys_table(dev).data.ptr
                a.coords, a.tiles = xyz.data.ptr, tiles.data.ptr
                a.si, a.sj = gi['xyz'].data.ptr, gj['xyz'].data.ptr
                a.pairs, a.prims = pairs.data.ptr, prims.data.ptr
                a.fmi, a.fmj = fm[li].data.ptr, fm[lj].data.ptr
                a.fi, a.fj = fc[li].data.ptr, fc[lj].data.ptr
                if name == 'cosx_k':
                    a.gi, a.gj = out[li].data.ptr, out[lj].data.ptr
                else:
                    a.ei, a.ej = out[li].data.ptr, out[lj].data.ptr
                    a.eg = out['grid'].data.ptr
                a.kfull, a.klr, a.omega, a.tol = kfull, klr, omega, tol
                a.nish, a.njsh, a.npts, a.ntile = gi['nsh'], gj['nsh'], npts, ntile
                a.ldi, a.ldj = fc[li].shape[1], fc[lj].shape[1]
                nj = _group_size(lj, ndm)
                ptr, bra = self._neighbours(li, lj, name == 'cosx_grad', nj)
                a.nptr, a.nbr = ptr.data.ptr, bra.data.ptr
                buf = np.frombuffer(bytes(a), dtype=np.dtype(
                    ('V', ctypes.sizeof(a))))
                _kernel(li, lj, ndm, klr != 0, name, dev)(
                    (ntile, len(ptr) - 1), (NPT,), (buf,))

    def _contract(self, f, wt, p0, p1, ops):
        """G[n, ao, g] = sum A(g) F(g); wt = w max|phi| weighs the screening."""
        import cupy as cp
        fc = {ang: self._to_cart(f, ang) for ang in self.groups}
        fm = {ang: self._shell_max(fc[ang] * wt, ang) for ang in fc}
        gc = {ang: cp.zeros_like(fc[ang]) for ang in fc}
        self._run('cosx_k', len(f), p0, p1, fc, fm, ops, gc, self.tol)
        out = cp.empty_like(f)
        for ang in fc:
            self._from_cart(out, gc.pop(ang), ang)
        return out

    def _chunks(self, ndm, ncopy):
        """Point ranges whose F and G arrays take a third of the free memory."""
        import cupy as cp
        free = cp.cuda.runtime.memGetInfo()[0] \
            + cp.get_default_memory_pool().free_bytes()
        nao = self.smol.nao_nr(cart=True)
        n = int(free * .3 / (8 * nao * ndm * ncopy)) // AO_BLOCK * AO_BLOCK
        return lib.prange(0, self.npts, min(max(n, AO_BLOCK), 65536))

    # -------------------------------------------------------------- public
    def get_k(self, dms, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        """K_mn = sum_kl (mk|nl) D_kl for real AO densities (n, nao, nao) or
        (nao, nao); omega > 0 alone gives the erf, omega < 0 the erfc part."""
        import cupy as cp
        ops = operators(self.mol, omega, lr_factor, sr_factor)
        dms, shape = densities(cp, dms, self.mol.nao, hermi)
        if self.relative_tol:
            # Each density can have a different scale, including in UHF.
            scale = cp.minimum(1., abs(dms).max(axis=(1, 2), keepdims=True))
            scale = cp.where(scale == 0., 1., scale)
            dms = dms / scale
        if hermi == 0:                  # keeps K[D^T] = K[D]^T
            dms = cp.concatenate((dms, dms.transpose(0, 2, 1)))
        out = cp.empty_like(dms)
        for i in range(0, len(dms), 2):
            batch = dms[i:i + 2]
            if self.mode == 'one-sided':
                out[i:i + 2] = self._get_k(batch, ops, self.sns, None)
            else:
                out[i:i + 2] = self._get_k(batch, ops, self.proj, self.proj)
                if self.mode == 'variational':
                    # B(P,P)-B(P-I,P-I) = [B(R,I)+B(I,R)]/2.
                    out[i:i + 2] -= self._get_k(batch, ops, self.delta, self.delta)
        if hermi == 0:
            n = len(out) // 2
            out = .5 * (out[:n] + out[n:].transpose(0, 2, 1))
        else:
            sign = -1 if hermi == 2 else 1
            out = .5 * (out + sign * out.transpose(0, 2, 1))
        if self.relative_tol:
            out *= scale
        return out.reshape(shape)

    def _fitted_dm(self, dms, proj):
        """F = sum_l dt[:, l] phi_l with the fitted orbitals."""
        import cupy as cp
        d = cp.stack([self.opt.sort_orbitals(x, axis=[0, 1]) for x in dms])
        dt = d.transpose(0, 2, 1)
        return d, dt if proj is None else dt @ proj.T

    def _get_k(self, dms, ops, outer, inner):
        import cupy as cp
        n, nao = dms.shape[:2]
        _, dt = self._fitted_dm(dms, inner)
        k = cp.zeros((n, nao, nao))
        for p0, p1 in self._chunks(n, 5):
            f = cp.empty((n, nao, p1 - p0))
            wt = cp.empty(p1 - p0)
            aos = []
            for q0, q1 in lib.prange(p0, p1, AO_BLOCK):
                ao, idx = self._eval_ao(q0, q1)
                w = self.w[q0:q1]
                f[:, :, q0 - p0:q1 - p0] = dt[:, :, idx] @ ao
                wt[q0 - p0:q1 - p0] = w * abs(ao).max(axis=0)
                aos.append((ao * w, idx))
            g = self._contract(f, wt, p0, p1, ops)
            f = None
            for (q0, q1), (ao, idx) in zip(lib.prange(p0, p1, AO_BLOCK), aos):
                for i in range(n):
                    k[i][idx] += ao @ g[i, :, q0 - p0:q1 - p0].T
        if outer is not None:
            k = outer.T @ k
        return cp.stack([self.opt.unsort_orbitals(x, axis=[0, 1]) for x in k])

    def grad(self, dms, omega=None, lr_factor=None, sr_factor=None):
        """d/dR sum_n tr(D_n K[D_n]) at fixed symmetric D, (natm, 3), with the
        response of the grid points, their weights and the overlap fit."""
        import cupy as cp
        ops = operators(self.mol, omega, lr_factor, sr_factor)
        dms, _ = densities(cp, dms, self.mol.nao, gradient=True)
        result = np.zeros((self.mol.natm, 3))
        for i in range(0, len(dms), 2):
            batch = dms[i:i + 2]
            if self.relative_tol:
                scale = float(abs(batch).max())
                if scale == 0.:
                    continue
                scale = min(scale, 1.)
                batch = batch / scale
            else:
                scale = 1.
            g = self._grad(batch, ops, self.proj)
            if self.mode in ('variational', 'one-sided'):
                # Both have the same scalar at symmetric D. d(P-I)=dP.
                g -= self._grad(batch, ops, self.delta)
            result += (scale ** 2) * g
        return result

    def _grad(self, dms, ops, proj):
        import cupy as cp
        n, nao = dms.shape[:2]
        d, dt = self._fitted_dm(dms, proj)
        eg = cp.zeros(self.npts)               # dE/dw_g
        xg = cp.zeros((3, self.npts))          # dE/dr_g
        eao = cp.zeros((3, nao))
        esh = {ang: cp.zeros((g['nsh'], 3)) for ang, g in self.groups.items()}
        m = cp.zeros((n, nao, nao))
        for p0, p1 in self._chunks(n, 12):
            f = cp.empty((n, nao, p1 - p0))
            wt = cp.empty(p1 - p0)
            for q0, q1 in lib.prange(p0, p1, AO_BLOCK):
                ao, idx = self._eval_ao(q0, q1)
                f[:, :, q0 - p0:q1 - p0] = dt[:, :, idx] @ ao
                wt[q0 - p0:q1 - p0] = self.w[q0:q1] * abs(ao).max(axis=0)
            g = self._contract(f, wt, p0, p1, ops)
            eg[p0:p1] = cp.einsum('nig,nig->g', f, g)
            for q0, q1 in lib.prange(p0, p1, AO_BLOCK):
                ao, idx = self._eval_ao(q0, q1, 1)
                w = self.w[q0:q1]
                gq = g[:, :, q0 - p0:q1 - p0]
                y = 0.
                for i in range(n):
                    m[i][idx] += (ao[0] * w) @ gq[i].T
                    y = y + dt[i][:, idx].T @ gq[i]
                t = 2 * w * ao[1:] * y
                eao[:, idx] -= t.sum(axis=2)
                xg[:, q0:q1] += t.sum(axis=1)
            sw = cp.sqrt(self.w[p0:p1])
            fc = {ang: self._to_cart(f, ang) * sw for ang in self.groups}
            f = g = gq = None
            fm = {ang: self._shell_max(fc[ang], ang) for ang in fc}
            out = dict(esh, grid=cp.zeros((3, p1 - p0)))
            self._run('cosx_grad', n, p0, p1, fc, fm, ops, out, self.tol)
            xg[:, p0:p1] += out['grid']
            fc = out = None
        if self.fit_ovlp:
            cm = sum(d[i] @ m[i].T for i in range(n))
            z = cp.linalg.solve(self.sn, cm.T).T
            q = cp.linalg.solve(self.sn, self.ovlp @ z)
            q = .5 * (q + q.T)
            z = z + z.T
            for p0, p1 in lib.prange(0, self.npts, AO_BLOCK):
                ao, idx = self._eval_ao(p0, p1, 1)
                y = q[idx[:, None], idx] @ ao[0]
                eg[p0:p1] -= cp.einsum('ig,ig->g', y, ao[0])
                t = 2 * self.w[p0:p1] * ao[1:] * y
                eao[:, idx] += t.sum(axis=2)
                xg[:, p0:p1] -= t.sum(axis=1)
            s1 = cp.asarray(self.mol.intor('int1e_ipovlp', comp=3))
            s1 = cp.stack([self.opt.sort_orbitals(x, axis=[0, 1]) for x in s1])
            eao -= cp.einsum('xij,ij->xi', s1, z)
        natm = self.mol.natm
        de = np.zeros((natm, 3))
        smol = self.smol
        np.add.at(de, np.repeat(smol._bas[:, ATOM_OF], np.diff(smol.ao_loc_nr())),
                  eao.T.get())
        for ang, g in self.groups.items():
            np.add.at(de, g['atm'], esh[ang].get())
        np.add.at(de, self.atm_idx, xg.T.get())
        return de + weight_response(self, eg.get())


# -------------------------------------------------------------------- SCF
class _COSXHF:
    """Mixin: J by density fitting (integral direct), K by ``Exchange``.

    ``level`` is the grid of the first iterations and ``final_level`` the one
    on which the SCF converges (switched once max |dD| < ``grid_switch``)."""

    __name_mixin__ = 'COSX'
    _keys = {'with_df', 'level', 'final_level', 'cosx_tol', 'grid_switch',
             'rebuild_every', 'fit_ovlp', 'relative_tol'}

    def __init__(self, mf, with_df, level, final_level, tol, fit_ovlp,
                 relative_tol, grid_switch, rebuild_every):
        self.__dict__.update(mf.__dict__)
        self.with_df = with_df
        self.level, self.final_level = level, final_level
        self.cosx_tol, self.fit_ovlp = tol, fit_ovlp
        self.relative_tol = relative_tol
        self.grid_switch = .02 if grid_switch is None else grid_switch
        self.rebuild_every = 10 if rebuild_every is None else rebuild_every
        self.direct_scf = True
        self._eri = None
        self._engines = {}
        self._coarse, self._nbuild = False, 0
        self._last_grid = None

    def engine(self, level=None):
        """The ``Exchange`` object of a grid level (the current one)."""
        if level is None:
            level = self.level if self._coarse else self.final_level
        key = level, self.cosx_tol, self.fit_ovlp, self.relative_tol
        if key not in self._engines:
            if fit_mode(self.fit_ovlp) == 'one-sided':
                raise ValueError('one-sided COSX is not self-adjoint in SCF')
            self._engines.clear()
            self._engines[key] = Exchange(self.mol, level, self.cosx_tol,
                                          self.fit_ovlp, relative_tol=self.relative_tol)
        return self._engines[key]

    def reset(self, mol=None):
        super().reset(mol)
        self.with_df.reset(self.mol)
        self._engines = {}
        self._last_grid = None
        return self

    def scf(self, dm0=None, **kwargs):
        self._coarse, self._nbuild = self.level != self.final_level, 0
        self._last_grid = None
        try:
            e = super().scf(dm0, **kwargs)
            if self.converged and self._coarse:
                self._coarse, self._nbuild = False, 0
                self._last_grid = None
                e = super().scf(self.make_rdm1(), **kwargs)
            return e
        finally:
            self._coarse = False
    kernel = scf

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if dm is None:
            dm = self.make_rdm1()
        full = dm_last is None or vhf_last is None
        if not full and self._coarse and float(
                abs(dm - dm_last).max()) < self.grid_switch:
            self._coarse, full = False, True
        key = (self.level if self._coarse else self.final_level,
               self.cosx_tol, self.fit_ovlp, self.relative_tol)
        if key != self._last_grid:
            full = True
        self._nbuild = 0 if full else self._nbuild + 1
        if self._nbuild >= self.rebuild_every:
            self._nbuild, full = 0, True
        if full:
            dm_last = vhf_last = None
        result = super().get_veff(mol, dm, dm_last, vhf_last, hermi)
        self._last_grid = key
        return result

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        if omega:
            raise NotImplementedError('attenuated Coulomb matrix with COSX')
        import cupy as cp
        if dm is None:
            dm = self.make_rdm1()
        dm = cp.asarray(dm).view(cp.ndarray)
        nao = dm.shape[-1]
        return cp.stack([self.with_df.get_jk(x, hermi, with_k=False)[0]
                         for x in dm.reshape(-1, nao, nao)]).reshape(dm.shape)

    def get_k(self, mol=None, dm=None, hermi=1, omega=None, lr_factor=None,
              sr_factor=None):
        import cupy as cp
        if dm is None:
            dm = self.make_rdm1()
        return self.engine().get_k(cp.asarray(dm).view(cp.ndarray), hermi,
                                   omega, lr_factor, sr_factor)

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True,
               omega=None):
        return (self.get_j(mol, dm, hermi, omega) if with_j else None,
                self.get_k(mol, dm, hermi, omega) if with_k else None)

    def Gradients(self):
        g = super().Gradients()
        return lib.set_class(_COSXGrad(g), (_COSXGrad, g.__class__))
    nuc_grad_method = Gradients

    def undo_cosx(self):
        """The parent mean-field object with exact integrals."""
        obj = lib.view(self, lib.drop_class(self.__class__, _COSXHF))
        for key in (*_COSXHF._keys, '_engines', '_coarse', '_nbuild', '_last_grid'):
            obj.__dict__.pop(key, None)
        return obj

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError('not available with COSX')
    Hessian = to_cpu = density_fit = _unsupported


class _COSXGrad:
    __name_mixin__ = 'COSX'

    def __init__(self, g):
        self.__dict__.update(g.__dict__)

    def jk_energy_per_atom(self, dm=None, j_factor=1, k_factor=1, omega=0,
                           hermi=1, verbose=None):
        """d/dR of j_factor E_J - k_factor E_K at fixed symmetric density,
        with E_K = tr(D K)/4 (restricted) or sum_s tr(D_s K_s)/2."""
        import cupy as cp
        mf = self.base
        dm = cp.asarray(mf.make_rdm1() if dm is None else dm).view(cp.ndarray)
        de = np.zeros((mf.mol.natm, 3))
        if j_factor:
            if omega:
                raise NotImplementedError('attenuated Coulomb gradient')
            de += j_factor * _j_grad(mf, dm if dm.ndim == 2 else dm.sum(axis=0))
        if k_factor:
            fac = .25 if dm.ndim == 2 else .5
            de -= fac * k_factor * mf.engine().grad(dm, omega)
        return de


def _j_grad(mf, dm):
    from gpu4pyscf.df.grad.rhf import _j_energy_per_atom
    from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
    from gpu4pyscf.gto.mole import SortedMole
    opt = Int3c2eOpt(SortedMole.from_mol(mf.mol, decontract=True),
                     mf.with_df.auxmol).build()
    return _j_energy_per_atom(opt, dm, hermi=1)


def cosx(mf, auxbasis='def2-universal-jfit', level=1, final_level=2, tol=1e-12,
         fit_ovlp=True, *, relative_tol=False, grid_switch=None,
         rebuild_every=None):
    """RIJCOSX version of an RHF, UHF, RKS or UKS object of PySCF or GPU4PySCF.

    The SCF starts on grid ``level`` and converges on ``final_level``, so its
    energy is stationary there up to SCF and screening errors. The default
    symmetric overlap fit agrees with PySCF SGX. 'variational' gives the
    energy of the published one-sided fit and its self-adjoint Fock operator.
    Set relative_tol=True to normalize small K increments before screening.
    tol controls CUDA screening. CPU uses PySCF's direct_scf_tol and SGX.
    rebuild_every=1 forces full builds. grid_switch=0 forces two SCFs
    when the coarse and fine grids differ.
    """
    from pyscf import scf as cpu_scf
    level, final_level = check_level(level), check_level(final_level)
    tol = check_tol(tol, 'tol')
    mode = fit_mode(fit_ovlp)
    if mode == 'one-sided':
        raise ValueError("one-sided COSX is not self-adjoint, use 'variational' for SCF")
    if grid_switch is not None:
        grid_switch = check_tol(grid_switch, 'grid_switch')
    if rebuild_every is not None:
        rebuild_every = positive_int(rebuild_every, 'rebuild_every')
    relative_tol = check_relative(relative_tol)
    if level > final_level:
        raise ValueError('final_level must not be below level')
    if isinstance(mf, cpu_scf.hf.SCF):
        _check_method(mf, cpu_scf)
        return cpu_cosx(mf, auxbasis, level, final_level, mode, relative_tol,
                        grid_switch, rebuild_every)
    if not type(mf).__module__.startswith(('gpu4pyscf', 'electrolites', 'pyscf')) \
            or not hasattr(mf, 'get_veff'):
        raise TypeError('expected a PySCF or GPU4PySCF mean-field object')
    from gpu4pyscf import scf
    from gpu4pyscf.df.df import DF
    if not isinstance(mf, scf.hf.SCF):
        raise TypeError('expected a PySCF or GPU4PySCF mean-field object')
    if isinstance(mf, _COSXHF):
        raise ValueError('COSX is already applied')
    _check_method(mf, scf)
    new = _COSXHF(mf, DF(mf.mol, auxbasis), level, final_level, tol, fit_ovlp,
                  relative_tol, grid_switch, rebuild_every)
    return lib.set_class(new, (_COSXHF, mf.__class__))


def _check_method(mf, scf):
    if hasattr(mf, 'with_df'):
        raise ValueError('apply cosx() to an object without density fitting')
    if hasattr(mf.mol, 'lattice_vectors'):
        raise NotImplementedError('COSX for periodic systems')
    if isinstance(mf, (scf.rohf.ROHF, scf.ghf.GHF)) or not isinstance(
            mf, (scf.hf.RHF, scf.uhf.UHF)):
        raise NotImplementedError('COSX supports RHF, UHF, RKS and UKS')
    if mf.istype('_Solvation'):
        raise ValueError('apply cosx() before the solvent model')


def exchange_factors(mf):
    """((c, omega), ...): the exchange operator of mf is sum c K(omega), with
    omega = 0 the full-range and omega > 0 the erf-attenuated K."""
    if not mf.istype('KohnShamDFT'):
        return ((1., 0.),)
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    terms = [(float(hyb), 0.)]
    if omega and alpha != hyb:
        terms.append((float(alpha - hyb), abs(float(omega))))
    return tuple(t for t in terms if t[0])


def energy_on_grid(mf, level):
    """The energy of a converged COSX calculation with K, and only K, taken on
    another grid: a one-step final-grid energy.  It is not variational there,
    so the gradient of ``mf`` is not its derivative."""
    if not mf.converged:
        raise ValueError('converge the SCF first')
    dm = mf.make_rdm1()
    gpu = isinstance(mf, _COSXHF)
    if not gpu and not hasattr(mf, 'undo_sgx'):
        raise TypeError('expected an object made by cosx()')
    if gpu:
        new = Exchange(mf.mol, level, mf.cosx_tol, mf.fit_ovlp,
                       relative_tol=mf.relative_tol)
        old = mf.engine()
        dm = dm.view(type(new.w))
        diff = [new.get_k(dm, 1, w) - old.get_k(dm, 1, w)
                for _, w in exchange_factors(mf)]
    else:
        fit = ('variational' if getattr(mf.with_df, 'variational', False)
               else mf.with_df.fit_ovlp)
        new = cosx(mf.undo_sgx(), mf.auxbasis, level, level, fit_ovlp=fit,
                   relative_tol=getattr(mf.with_df, 'relative_tol', False))
        new.with_df.build(level)
        diff = [new.with_df.get_jk(dm, 1, with_j=False, omega=w or None)[1]
                - mf.with_df.get_jk(dm, 1, with_j=False, omega=w or None)[1]
                for _, w in exchange_factors(mf)]
    fac = .25 if dm.ndim == 2 else .5
    return mf.e_tot - fac * sum(c * float((k * dm).sum()) for (c, _), k in
                                zip(exchange_factors(mf), diff))
