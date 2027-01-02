"""Seminumerical (chain-of-spheres) Coulomb matrix, COS-J (roadmap A01).

With the density rho(g) and the potential integrals A_mn(g) = (m| 1/|r - g| |n)
on a grid::

    J_mn = sum_g w_g rho(g) A_mn(g),     E_J = tr(D J)/2

This is the operator that the ORCA 7 manual prints for COS-BUPO/J, evaluated
directly, without its multipole far field and on the grids of ``cosx``. By
default the density uses the overlap fit of COSX, rho = phi^T Sn^-1 S D phi, so
that the grid holds the exact number of electrons. fit_ovlp=False is the
printed equation. J is not the derivative of E_J. form='variational' uses that
derivative in the SCF and has an analytic gradient. See ``docs/M6_COSJ.md``.

    from electrolites.cosj import cosj
    mf = cosj(mol.RKS(xc='pbe'), form='variational').run()
    g = mf.nuc_grad_method().kernel()
"""
import numpy as np
from pyscf import lib
from pyscf.dft.numint import eval_ao

from ._cosx_common import (check_level, densities, get_grid, positive_int,
                           weight_response)
from ._population import host
from .cosx import _check_method, _COSXHF, tile_order
from ._cosx_cpu import _CPUHF

__all__ = ['cosj', 'Coulomb']

FORMS = ('one-sided', 'variational')


def _check_form(form):
    if form not in FORMS:
        raise ValueError(f'form must be one of {FORMS}')
    return form


def _check_fit(fit_ovlp):
    if not isinstance(fit_ovlp, (bool, np.bool_)):
        raise ValueError('fit_ovlp must be a boolean')
    return bool(fit_ovlp)


class Coulomb:
    """Seminumerical J and the derivative of E_J on one grid.

    'one-sided' is J[D] = sum_g w_g rho_g A(g). Its adjoint on symmetric
    matrices is sum_g w_g phi phi^T tr(D A(g)), times Sn^-1 S with the fit, and
    'variational' is the mean of both, the derivative of E_J. The CPU integrals come unscreened from
    libcint, the GPU integrals from GPU4PySCF with its 1e-13 screening."""

    def __init__(self, mol, level=3, form='one-sided', fit_ovlp=True,
                 grids=None, gpu=False, blocksize=None):
        if hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('COS-J for periodic systems')
        if mol.omega:
            raise NotImplementedError('COS-J needs the full-range Coulomb operator')
        self.mol, self.level, self.form = mol, level, _check_form(form)
        self.fit_ovlp = _check_fit(fit_ovlp)
        coords, weights, atoms, self.grids = get_grid(
            mol, level, grids, self.fit_ovlp)
        idx = tile_order(coords)
        self.coords, self.weights, self.atm_idx = coords[idx], weights[idx], atoms[idx]
        self.npts = len(idx)
        self.gpu = bool(gpu)
        if blocksize is None:
            # The CPU keeps the (points, nao, nao) integrals of one block.
            blocksize = 8192 if gpu else max(16, min(256, int(1e9 / 8 / mol.nao**2)))
        self.blocksize = positive_int(blocksize, 'blocksize')
        if self.gpu:
            import cupy
            from gpu4pyscf.dft.numint import _GDFTOpt
            self.xp = cupy
            self.opt = _GDFTOpt.from_mol(mol)
            self._int_opt = {}
        else:
            self.xp = np
        self.sns = None
        if self.fit_ovlp:
            self.sn = self._moment(self.xp.asarray(self.weights))
            self.sns = self.xp.linalg.solve(
                self.sn, self.xp.asarray(mol.intor_symmetric('int1e_ovlp')))
            if not bool(self.xp.isfinite(self.sns).all()):
                raise np.linalg.LinAlgError('COS-J numerical overlap is singular')

    def _blocks(self):
        for p0, p1 in lib.prange(0, self.npts, self.blocksize):
            yield slice(p0, p1)

    def _intopt(self, symmetric):
        if symmetric not in self._int_opt:
            from gpu4pyscf.gto.int3c1e import VHFOpt
            opt = self._int_opt[symmetric] = VHFOpt(self.mol)
            opt.build(1e-13, aosym=symmetric)
        return self._int_opt[symmetric]

    def _ao(self, sl, deriv=0):
        """AO values, (nao, points) or (4, nao, points)."""
        if self.gpu:
            from gpu4pyscf.dft.numint import eval_ao as gpu_ao
            return gpu_ao(self.mol, self.xp.asarray(self.coords[sl]), deriv=deriv,
                          gdftopt=self.opt, transpose=False)
        return eval_ao(self.mol, self.coords[sl], deriv=deriv).swapaxes(-1, -2)

    def _moment(self, q):
        """sum_g q_g phi phi^T."""
        m = self.xp.zeros((self.mol.nao, self.mol.nao))
        for sl in self._blocks():
            ao = self._ao(sl)
            m += (ao * q[sl]) @ ao.T
        return .5 * (m + m.T)

    def _fitted(self, ds):
        """Symmetric matrices whose density on the grid is the fitted one."""
        if not self.fit_ovlp:
            return ds
        m = self.sns @ ds
        return .5 * (m + m.transpose(0, 2, 1))

    def _rho(self, ds):
        xp = self.xp
        rho = xp.empty((len(ds), self.npts))
        for sl in self._blocks():
            ao = self._ao(sl)
            for i, d in enumerate(ds):
                rho[i, sl] = xp.einsum('ig,ig->g', d @ ao, ao)
        return rho

    def _potentials(self, ds, q, want_v):
        """sum_g q_g A(g) and tr(D A(g)) for each density."""
        xp = self.xp
        j, v = xp.zeros_like(ds), xp.zeros_like(q)
        if self.gpu:
            from gpu4pyscf.gto.int3c1e import int1e_grids
            xyz, opt = xp.asarray(self.coords), self._intopt(True)
            for i, d in enumerate(ds):
                j[i] = int1e_grids(self.mol, xyz, charges=q[i], intopt=opt)
                if want_v:
                    v[i] = int1e_grids(self.mol, xyz, dm=d, intopt=opt).ravel()
            return j, v
        n = self.mol.nao
        for sl in self._blocks():
            a = self.mol.intor('int1e_grids', grids=self.coords[sl]).reshape(-1, n * n)
            j += (q[:, sl] @ a).reshape(-1, n, n)
            if want_v:
                v[:, sl] = (a @ ds.reshape(-1, n * n).T).T
        return j, v

    def get_j(self, dms, hermi=1):
        """J for real AO densities, with the leading axes preserved."""
        xp = self.xp
        ds, shape = densities(xp, dms, self.mol.nao, hermi)
        if hermi == 2:
            return xp.zeros(shape)
        ds = .5 * (ds + ds.transpose(0, 2, 1))
        w = xp.asarray(self.weights)
        both = self.form == 'variational'
        j, v = self._potentials(ds, self._rho(self._fitted(ds)) * w, both)
        if both:
            for i in range(len(ds)):
                y = self._moment(v[i] * w)
                j[i] += y if self.sns is None else y @ self.sns
            j *= .5
        return (.5 * (j + j.transpose(0, 2, 1))).reshape(shape)

    def energy(self, dm):
        """E_J = tr(D J[D])/2, the same number for both forms."""
        xp = self.xp
        ds, _ = densities(xp, dm, self.mol.nao)
        if len(ds) != 1:
            raise ValueError('pass one total density')
        ds = .5 * (ds + ds.transpose(0, 2, 1))
        q = self._rho(self._fitted(ds)) * xp.asarray(self.weights)
        j, _ = self._potentials(ds, q, False)
        return .5 * float(xp.sum(ds * j))

    def nelec_error(self, dm):
        """The integrated density without the fit minus tr(D S), a cheap check
        of the grid."""
        ds, _ = densities(self.xp, dm, self.mol.nao)
        n = host(self._rho(ds) @ self.xp.asarray(self.weights))
        return n - np.einsum('nij,ji->n', host(ds), self.mol.intor_symmetric('int1e_ovlp'))

    def grad(self, dm):
        """dE_J/dR at a fixed symmetric density, (natm, 3), with the motion of
        the grid points and the derivative of their weights."""
        xp, mol = self.xp, self.mol
        ds, _ = densities(xp, dm, mol.nao, gradient=True)
        if len(ds) != 1:
            raise ValueError('pass one total density')
        w = xp.asarray(self.weights)
        fit = self._fitted(ds)
        rho = self._rho(fit)
        q = rho[0] * w
        _, v = self._potentials(ds, rho * w, True) if self.gpu else (None, xp.zeros_like(rho))
        d, n = ds[0], mol.nao
        eao, xg = xp.zeros((3, n)), xp.zeros((3, self.npts))
        if self.gpu:
            from gpu4pyscf.gto.int3c1e_ip import int1e_grids_ip1, int1e_grids_ip2
            xyz, opt = xp.asarray(self.coords), self._intopt(False)
            # GPU4PySCF 1.8.1 returns electron derivatives, as libcint does.
            eao -= int1e_grids_ip1(mol, xyz, dm=d, charges=q, intopt=opt).reshape(3, n)
            xg -= .5 * int1e_grids_ip2(mol, xyz, dm=d, charges=q,
                                       intopt=opt).reshape(3, -1)
        for sl in self._blocks():
            if not self.gpu:
                a = mol.intor('int1e_grids', grids=self.coords[sl]).reshape(-1, n * n)
                v[0, sl] = a @ d.ravel()
                # The electron derivative of the first AO is minus its center
                # derivative. Translation gives the derivative of the point.
                a = mol.intor('int1e_grids_ip', grids=self.coords[sl], comp=3)
                t = np.einsum('xgij,ij->xig', a.reshape(3, -1, n, n), d) * q[sl]
                eao -= t.sum(axis=2)
                xg[:, sl] += t.sum(axis=1)
            ao = self._ao(sl, 1)
            t = ao[1:] * (fit[0] @ ao[0]) * (w[sl] * v[0, sl])
            eao -= t.sum(axis=2)
            xg[:, sl] += t.sum(axis=1)
        eg = .5 * rho[0] * v[0]
        if self.fit_ovlp:
            # <C,dR>/2 = <Z,dS> - <Z R^T,dSn> with R = Sn^-1 S, C = Y D.
            z = .5 * xp.linalg.solve(self.sn, self._moment(w * v[0]) @ d)
            y = z @ self.sns.T
            y, z = y + y.T, z + z.T
            eao -= xp.einsum('xij,ij->xi', xp.asarray(mol.intor('int1e_ipovlp', comp=3)), z)
            for sl in self._blocks():
                ao = self._ao(sl, 1)
                ya = y @ ao[0]
                eg[sl] -= .5 * xp.einsum('ig,ig->g', ya, ao[0])
                t = ao[1:] * ya * w[sl]
                eao += t.sum(axis=2)
                xg[:, sl] -= t.sum(axis=1)
        eao, de = host(eao), np.zeros((mol.natm, 3))
        for i, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            de[i] = eao[:, p0:p1].sum(axis=1)
        np.add.at(de, self.atm_idx, host(xg).T)
        return de + weight_response(self, host(eg))


class _COSJHF:
    """Mixin: J from ``Coulomb``, all other terms from the parent."""

    __name_mixin__ = 'COSJ'
    _keys = {'cosj_level', 'cosj_form', 'cosj_fit'}

    def __init__(self, mf, level, form, fit_ovlp):
        self.__dict__.update(mf.__dict__)
        self.cosj_level, self.cosj_form, self.cosj_fit = level, form, fit_ovlp
        self._cosj = None

    def coulomb(self):
        """The ``Coulomb`` object of the current geometry."""
        key = self.cosj_level, self.cosj_form, self.cosj_fit
        if self._cosj is None or self._cosj[0] != key:
            self._cosj = key, Coulomb(self.mol, *key, gpu=_is_gpu(self))
        return self._cosj[1]

    def reset(self, mol=None):
        super().reset(mol)
        self._cosj = None
        return self

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        if omega:
            raise NotImplementedError('attenuated Coulomb matrix with COS-J')
        if dm is None:
            dm = self.make_rdm1()
        xp = self.coulomb().xp
        return self.coulomb().get_j(xp.asarray(dm).view(xp.ndarray), hermi)

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True,
               omega=None):
        if dm is None:
            dm = self.make_rdm1()
        vj = vk = None
        if with_j:
            vj = self.get_j(mol, dm, hermi, omega)
        if with_k and _is_gpu(self):
            vk = self.get_k(mol, dm, hermi, omega)
        elif with_k:
            vk = super().get_jk(mol, dm, hermi, with_j=False, omega=omega)[1]
        return vj, vk

    def Gradients(self):
        if self.cosj_form != 'variational':
            raise NotImplementedError("the one-sided COS-J SCF is not stationary, "
                                      "use form='variational' for gradients")
        g = super().Gradients() if _is_gpu(self) else super().nuc_grad_method()
        return lib.set_class(g, (_COSJGrad, g.__class__))
    nuc_grad_method = Gradients

    def undo_cosj(self):
        """The parent mean-field object."""
        obj = lib.view(self, lib.drop_class(self.__class__, _COSJHF))
        for key in (*_COSJHF._keys, '_cosj'):
            obj.__dict__.pop(key, None)
        return obj

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError('not available with COS-J')
    Hessian = to_cpu = to_gpu = density_fit = _unsupported


class _COSJGrad:
    """Remove the J of the parent gradient and add the derivative of E_J."""
    __name_mixin__ = 'COSJ'

    # CPU: the parent contracts derivative matrices.
    def get_jk(self, mol=None, dm=None, hermi=0, with_j=True, with_k=True,
               omega=None, **kwargs):
        if dm is None:
            dm = self.base.make_rdm1()
        dm = np.asarray(dm)
        vj = vk = None
        if with_j:
            n = dm.size // dm.shape[-1]**2
            vj = lib.tag_array(np.zeros(dm.shape[:-2] + (3,) + dm.shape[-2:]),
                               aux=np.zeros((n, n, self.mol.natm, 3)))
        if with_k and hasattr(self.base, 'with_df'):
            vk = super().get_jk(mol, dm, hermi, with_j=False, omega=omega)[1]
        elif with_k:
            vk = super().get_k(mol, dm, hermi, omega)
        return vj, vk

    def get_j(self, mol=None, dm=None, hermi=0, omega=None):
        return self.get_jk(mol, dm, hermi, with_k=False, omega=omega)[0]

    def get_k(self, mol=None, dm=None, hermi=0, omega=None):
        return self.get_jk(mol, dm, hermi, with_j=False, omega=omega)[1]

    # GPU: the parent contracts energies.
    def jk_energy_per_atom(self, dm=None, j_factor=1, k_factor=1, **kwargs):
        if not k_factor:
            return np.zeros((self.mol.natm, 3))
        return super().jk_energy_per_atom(dm, 0, k_factor, **kwargs)

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        mf = self.base
        de = super().grad_elec(mo_energy, mo_coeff, mo_occ, atmlst)
        dm = mf.make_rdm1(mf.mo_coeff if mo_coeff is None else mo_coeff,
                          mf.mo_occ if mo_occ is None else mo_occ)
        xp = mf.coulomb().xp
        dm = xp.asarray(dm).view(xp.ndarray)
        g = mf.coulomb().grad(dm if dm.ndim == 2 else dm.sum(axis=0))
        return de + (g if atmlst is None else g[list(atmlst)])


def _is_gpu(mf):
    return any(c.__module__.startswith('gpu4pyscf') for c in type(mf).__mro__)


def cosj(mf, level=3, form='one-sided', fit_ovlp=True):
    """COS-J version of an RHF, UHF, RKS or UKS object of PySCF or GPU4PySCF.

    ``mf`` has exact integrals or is an object made by ``cosx``, which then
    supplies K. ``level`` is the J grid, 0 to 7 as in ``cosx``. 'one-sided' is
    the published operator, 'variational' makes the SCF energy stationary.
    fit_ovlp=False is the printed equation, whose error grows with the size of
    the molecule."""
    level, form = check_level(level), _check_form(form)
    fit_ovlp = _check_fit(fit_ovlp)
    if isinstance(mf, _COSJHF):
        raise ValueError('COS-J is already applied')
    if not hasattr(mf, 'get_veff') or not hasattr(mf, 'mol'):
        raise TypeError('expected a PySCF or GPU4PySCF mean-field object')
    if _is_gpu(mf):
        from gpu4pyscf import scf
    else:
        from pyscf import scf
    if not isinstance(mf, (_COSXHF, _CPUHF)):
        _check_method(mf, scf)
    elif mf.istype('_Solvation'):
        raise ValueError('apply cosj() before the solvent model')
    return lib.set_class(_COSJHF(mf, level, form, fit_ovlp), (_COSJHF, mf.__class__))
