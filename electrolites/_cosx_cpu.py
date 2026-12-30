"""Independent libcint exchange and PySCF integration for molecular COSX."""
import copy

import numpy as np
from pyscf import lib
from pyscf.dft.numint import eval_ao

from ._cosx_common import (densities, fit_mode, get_grid, operators, positive_int,
                           unpadded, weight_response)


class HostExchange:
    """Blocked, unscreened CPU reference for K and d tr(D K[D])/dR.

    Integrate the potential and its first derivative directly with libcint.
    Unlike the production CUDA and SGX builds, the variational fit contracts
    the two placements of the overlap correction explicitly. Memory for the
    point integrals is O(blocksize * nao**2).
    """

    def __init__(self, mol, level=2, fit_ovlp=True, grids=None, blocksize=256):
        if mol.has_ecp_soc() or hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('COSX needs a scalar molecular Hamiltonian')
        self.mol, self.level = mol, level
        self.mode = fit_mode(fit_ovlp)
        self.fit_ovlp = self.mode != 'none'
        self.blocksize = positive_int(blocksize, 'blocksize')
        self.coords, self.weights, self.atm_idx, self.grids = get_grid(
            mol, level, grids, self.fit_ovlp)
        self.npts = len(self.weights)
        self.sn = self.proj = self.sns = None
        if self.fit_ovlp:
            self.sn = np.zeros((mol.nao, mol.nao))
            for sl in self._blocks():
                ao = eval_ao(mol, self.coords[sl])
                self.sn += ao.T @ (ao * self.weights[sl, None])
            self.ovlp = mol.intor_symmetric('int1e_ovlp')
            self.sns = np.linalg.solve(self.sn, self.ovlp)
            self.proj = .5 * (self.sns + np.eye(mol.nao))

    def _blocks(self):
        for p0, p1 in lib.prange(0, self.npts, self.blocksize):
            yield slice(p0, p1)

    def fit_error(self):
        """Return max |Sn - S| or None if the fit is disabled."""
        return np.max(abs(self.sn - self.ovlp)) if self.fit_ovlp else None

    def _points(self, xyz, ops, deriv=False):
        full, lr, omega = ops
        name = 'int1e_grids_ip' if deriv else 'int1e_grids'
        # Use libcint erfc directly to test the CUDA full-minus-erf kernel.
        if lr and full == -lr:
            with self.mol.with_range_coulomb(-omega):
                return full * self.mol.intor(name, grids=xyz)
        if not full and lr:
            with self.mol.with_range_coulomb(omega):
                return lr * self.mol.intor(name, grids=xyz)
        with self.mol.with_range_coulomb(0.):
            a = self.mol.intor(name, grids=xyz)
            a *= full
        if lr:
            with self.mol.with_range_coulomb(omega):
                a += lr * self.mol.intor(name, grids=xyz)
        return a

    def _sides(self, ao):
        if self.mode == 'none':
            return ao, ao
        if self.mode == 'symmetric':
            x = ao @ self.proj
            return x, x
        return ao @ self.sns, ao

    def get_k(self, dms, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        """Return the real AO K on each supplied density, with leading axes preserved."""
        ops = operators(self.mol, omega, lr_factor, sr_factor)
        ds, shape = densities(np, dms, self.mol.nao, hermi)
        if hermi == 0:
            ds = np.concatenate((ds, ds.transpose(0, 2, 1)))
        k = np.zeros_like(ds)
        for sl in self._blocks():
            xyz, w = self.coords[sl], self.weights[sl, None]
            a = self._points(xyz, ops)
            left, right = self._sides(eval_ao(self.mol, xyz))
            for i, d in enumerate(ds):
                g = np.einsum('gij,gj->gi', a, right @ d)
                k[i] += (left * w).T @ g
                if self.mode == 'variational':
                    g = np.einsum('gij,gj->gi', a, left @ d)
                    k[i] += (right * w).T @ g
        if self.mode == 'variational':
            k *= .5
        if hermi == 0:
            k, kt = np.split(k, 2)
            k = .5 * (k + kt.transpose(0, 2, 1))
        else:
            k = .5 * (k + (1 if hermi == 1 else -1) * k.transpose(0, 2, 1))
        return k.reshape(shape)

    def grad(self, dms, omega=None, lr_factor=None, sr_factor=None):
        """Differentiate the scalar at fixed symmetric AO densities in bohr."""
        mol = self.mol
        ops = operators(mol, omega, lr_factor, sr_factor)
        ds, _ = densities(np, dms, mol.nao, gradient=True)
        eg = np.zeros(self.npts)
        de = np.zeros((mol.natm, 3))
        eao = np.zeros((3, mol.nao))
        c = np.zeros((mol.nao, mol.nao))
        for sl in self._blocks():
            xyz, w = self.coords[sl], self.weights[sl, None]
            ao = eval_ao(mol, xyz, deriv=1)
            a, ap = self._points(xyz, ops), self._points(xyz, ops, deriv=True)
            left, right = self._sides(ao[0])
            for d in ds:
                fl, fr = left @ d, right @ d
                gl = np.einsum('gij,gj->gi', a, fl)
                gr = np.einsum('gij,gj->gi', a, fr)
                eg[sl] += np.einsum('gi,gi->g', fl, gr)
                # Minus the derivative w.r.t. the AO centers. Translational
                # invariance gives the grid point derivative from the same sum.
                t = fl * np.einsum('xgij,gj->xgi', ap, fr)
                t += fr * np.einsum('xgij,gj->xgi', ap, fl)
                ul, ur = gr @ d.T, gl @ d.T
                if self.fit_ovlp:
                    # For P,P each contributes half of the same derivative.
                    c += ao[0].T @ (w * ul)
                if self.mode == 'symmetric':
                    u = (ul + ur) @ self.proj.T
                elif self.fit_ovlp:
                    u = ul @ self.sns.T + ur
                else:
                    u = ul + ur
                t += ao[1:] * u
                t *= w
                eao -= t.sum(axis=1)
                np.add.at(de, self.atm_idx[sl], t.sum(axis=2).T)
        if self.fit_ovlp:
            # <c, dR> = <z,dS> - <q,dSn>, R=Sn^{-1}S.
            z = np.linalg.solve(self.sn.T, c)
            q = z @ self.sns.T
            eao -= np.einsum('xij,ij->xi', mol.intor('int1e_ipovlp'), z + z.T)
            for sl in self._blocks():
                ao = eval_ao(mol, self.coords[sl], deriv=1)
                eg[sl] -= np.einsum('gi,gi->g', ao[0] @ q, ao[0])
                t = ao[1:] * (ao[0] @ (q + q.T)) * self.weights[sl, None]
                eao += t.sum(axis=1)
                np.add.at(de, self.atm_idx[sl], -t.sum(axis=2).T)
        for i, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[i] += eao[:, p0:p1].sum(axis=1)
        return de + weight_response(self, eg)


class _CPUData:
    """Keep PySCF's direct RI-J and sparse AO and potential contractions."""

    _keys = {'relative_tol', 'variational'}

    def get_jk(self, dm, hermi=1, vhfopt=None, with_j=True, with_k=True,
               direct_scf_tol=1e-13, omega=None):
        from pyscf.df import df_jk
        from pyscf.sgx import sgx_jk
        if omega is not None and not np.isfinite(omega):
            raise ValueError('COSX omega must be finite')
        if omega and with_j:
            raise NotImplementedError('attenuated Coulomb matrix with COSX')
        ds, shape = densities(np, dm, self.mol.nao, hermi)
        j = (df_jk.get_j(self, ds.reshape(shape), hermi, direct_scf_tol)
             if with_j else None)
        if not with_k:
            return j, None
        if self.grids is None:
            self.build()
        sgx = self
        if omega:
            # Isolate the range-dependent PJS data. The ordinary SGX
            # build() and reset() invalidate these children on grid changes.
            # The PySCF 2.13 SGX gradients find the prepared data using
            # this string key. Rebuild if distinct omegas round alike.
            key = '%.6f' % omega
            if getattr(self._rsh_df.get(key), '_cosx_omega', None) != omega:
                child = self.copy()
                child._pjs_data = child._rsh_df = child._full_dm = None
                child._vjopt = None
                child._cosx_omega = omega
                self._rsh_df[key] = child
            sgx = self._rsh_df[key]
        if self.relative_tol:
            scale = np.minimum(1., np.max(abs(ds), axis=(1, 2), keepdims=True))
            scale[scale == 0.] = 1.
            ds = ds / scale
        if hermi == 0:
            ds = np.concatenate((ds, ds.transpose(0, 2, 1)))
        with self.mol.with_range_coulomb(omega), lib.temporary_env(
                sgx, _full_dm=self._full_dm):
            k = sgx_jk.get_k_only(sgx, ds, 0, direct_scf_tol)
            if self.variational:
                # Both factors must change together. Keep the original
                # projector and integral tables intact for subsequent builds.
                other = sgx.copy()
                data = other._pjs_data = copy.copy(sgx._pjs_data)
                if not (data.sym_ovlp and data.fit_ovlp):
                    raise ValueError('variational COSX requires the symmetric SGX projector')
                data._overlap_correction_matrix = (
                    data._overlap_correction_matrix - np.eye(self.mol.nao))
                k -= sgx_jk.get_k_only(other, ds, 0, direct_scf_tol)
        if hermi == 0:
            k, kt = np.split(k, 2)
            k = .5 * (k + kt.transpose(0, 2, 1))
        else:
            k = .5 * (k + (1 if hermi == 1 else -1) * k.transpose(0, 2, 1))
        if self.relative_tol:
            k *= scale
        return j, k.reshape(shape)


class _CPUGrad:
    """Analytic derivative of the variational fit, using libcint directly."""

    def get_jk(self, mol=None, dm=None, hermi=1, vhfopt=None, with_j=True,
               with_k=True, direct_scf_tol=1e-13, omega=None):
        from pyscf.df.grad.rhf import get_j
        mf = self.base
        if with_j and omega:
            raise NotImplementedError('attenuated Coulomb gradient')
        if dm is None:
            dm = mf.make_rdm1()
        j = get_j(self, mol, dm, hermi) if with_j else None
        if not with_k:
            return j, None
        if not self.auxbasis_response or not self.sgx_grid_response:
            raise NotImplementedError('COSX requires auxiliary and grid response')
        if mol is not None and mol is not mf.mol:
            raise ValueError('use the current COSX geometry')
        engine = HostExchange(mf.mol, fit_ovlp='variational',
                              grids=unpadded(mf.with_df.grids))
        # Follow PySCF SGX's fully contracted gradient convention, using
        # DF gradient's .aux channel for the entire exchange contribution.
        g = engine.grad(dm, omega=omega)
        k = np.zeros(dm.shape[:-2] + (3,) + dm.shape[-2:])
        return j, lib.tag_array(k, aux=.5 * g[None, None])


class _CPUHF:
    __name_mixin__ = 'COSX'

    def scf(self, dm0=None, **kwargs):
        e = super().scf(dm0, **kwargs)
        df = self.with_df
        if (self.converged and df.grids is not None
                and df.grids.level != df.grids_level_f):
            # Loose SCF tolerances may converge before the switch criterion.
            level = df.grids_level_i
            try:
                df.grids_level_i = df.grids_level_f
                e = super().scf(self.make_rdm1(), **kwargs)
            finally:
                df.grids_level_i = level
        return e
    kernel = scf

    def nuc_grad_method(self):
        grad = super().nuc_grad_method()
        if self.with_df.variational:
            grad = lib.set_class(grad, (_CPUGrad, grad.__class__))
        return grad
    Gradients = nuc_grad_method

    def undo_sgx(self):
        parent = lib.view(self, lib.drop_class(self.__class__, _CPUHF))
        return parent.undo_sgx()

    undo_cosx = undo_sgx


def cpu_cosx(mf, auxbasis, level, final_level, mode, relative_tol,
             grid_switch, rebuild_every):
    from pyscf.sgx.sgx import sgx_fit
    out = sgx_fit(mf, auxbasis, pjs=True)
    df = out.with_df
    lib.set_class(df, (_CPUData, df.__class__))
    df.grids_level_i, df.grids_level_f = level, final_level
    df.fit_ovlp = mode != 'none'
    df.variational = mode == 'variational'
    df.relative_tol = relative_tol
    if df.variational:
        # The original density bounds do not directly bound the small
        # correction. Keep integral screening, disable density screening.
        df.sgx_tol_energy = df.sgx_tol_potential = None
    if grid_switch is not None:
        df.grids_switch_thrd = grid_switch
    if rebuild_every is not None:
        out.rebuild_nsteps = rebuild_every
    return lib.set_class(out, (_CPUHF, out.__class__))
