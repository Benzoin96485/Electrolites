"""Analytic (grid-free) Slater X-alpha DFT with variational Gaussian fits.

    from electrolites.adft import ADFT

    mf = ADFT(mol).run(conv_tol=1e-11)
    gradient = mf.nuc_grad_method().kernel()
    mp = mf.RPA(auxbasis='def2-svp-ri').run()
    mp.e_tot, mp.gradient()

The PySCF SCF driver supplies orbitals and DIIS. Both density-dependent terms
are assembled here without a numerical quadrature grid. See docs/M6_ADFT.md.
"""
from numbers import Integral

import numpy as np
from pyscf import lib, scf
from pyscf.grad import rhf as rhf_grad

from ._adft import CX, Fit, x_basis_from_output
from ._adft_response import NumericalHessian, excitations
from .rpa import RPA, _by_atom

__all__ = ['ADFT', 'RADFT', 'UADFT', 'x_basis_from_output']


class _SCF:
    _keys = {'alpha', 'auxbasis', 'x_basis', 'lmax_j', 'lmax_x', 'fit_tol',
             'fit_max_cycle', 'fit_backend'}

    def __init__(self, mol, *, alpha=2/3, auxbasis='def2-universal-jfit',
                 x_basis=None, lmax_j=3, lmax_x=2, fit_tol=1e-11, fit_max_cycle=30,
                 fit_backend='cpu'):
        if fit_backend not in ('cpu', 'gpu'):
            raise ValueError('ADFT: fit_backend must be cpu or gpu')
        self.fit_backend = fit_backend
        self._validate_mol(mol)
        super().__init__(mol)
        self.alpha, self.auxbasis, self.x_basis = alpha, auxbasis, x_basis
        self.lmax_j, self.lmax_x = lmax_j, lmax_x
        self.fit_tol, self.fit_max_cycle = fit_tol, fit_max_cycle
        self._fit = self._guess = None
        self.direct_scf = False

    @property
    def fit(self):
        """Integral cache for this geometry. Call reset after editing bases."""
        if self._fit is None:
            self._fit = Fit(self.mol, self.auxbasis, self.x_basis, self.alpha,
                            self.lmax_j, self.lmax_x, self.max_memory, self.fit_backend)
        return self._fit

    def _validate_mol(self, mol):
        if hasattr(mol, 'lattice_vectors') or mol.cart or mol.symmetry:
            raise NotImplementedError('ADFT: use spherical molecular AOs without symmetry')
        if mol.spin and self._fac == 2:
            raise ValueError('ADFT: nonzero spin requires unrestricted orbitals')

    def reset(self, mol=None):
        self._validate_mol(self.mol if mol is None else mol)
        self._fit = self._guess = None
        self.converged = False
        return super().reset(mol)

    def _spins(self, dm):
        d = np.asarray(self.make_rdm1() if dm is None else dm)
        n = self.mol.nao
        if d.shape != ((n, n) if self._fac == 2 else (2, n, n)):
            raise ValueError('ADFT: expected one restricted or two unrestricted densities')
        if np.iscomplexobj(d) or not np.isfinite(d).all() or not np.allclose(
                d, d.swapaxes(-2, -1), atol=1e-12, rtol=1e-12):
            raise ValueError('ADFT: reference densities must be real, symmetric and finite')
        return d[None] * .5 if self._fac == 2 else d

    def _solve(self, dens):
        if not (np.isfinite(self.fit_tol) and self.fit_tol > 0
                and isinstance(self.fit_max_cycle, Integral) and self.fit_max_cycle >= 0):
            raise ValueError('ADFT: invalid fit_tol or fit_max_cycle')
        guesses = self._guess or [None] * len(dens)
        result = tuple(self.fit.solve(q, self.fit_tol, self.fit_max_cycle, a)
                       for q, a in zip(self.fit.q(dens), guesses))
        self._guess = [fit.a.copy() for fit in result]
        return result

    def exchange_fit(self, dm=None):
        """Stationary coefficients, residual and energy for each independent spin."""
        return self._solve(self._spins(dm))

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        """J[D] + Vx[D_sigma]. Always rebuild from the full reference density."""
        if mol is not None and mol is not self.mol:
            raise ValueError('ADFT: call reset(mol) before changing geometry')
        dens = self._spins(dm)
        fits = self._solve(dens)
        total = self._fac * dens.sum(axis=0)
        vj = self.fit.j(total)
        vx = self.fit.vx(np.array([x.a for x in fits]))
        v = vj + (vx[0] if self._fac == 2 else vx)
        return lib.tag_array(v, ecoul=.5 * float((total * vj).sum()),
                             exc=self._fac * sum(x.energy for x in fits), vj=vj)

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        if h1e is None:
            h1e = self.get_hcore()
        if getattr(vhf, 'exc', None) is None:
            vhf = self.get_veff(dm=dm)
        e1 = self._fac * float((self._spins(dm) * h1e).sum())
        e2 = vhf.ecoul + vhf.exc
        self.scf_summary.update(e1=e1, coul=vhf.ecoul, exc=vhf.exc)
        return e1 + e2, e2

    def _response(self, mo_coeff, mo_occ, with_j):
        solutions = self.exchange_fit(self.make_rdm1(mo_coeff, mo_occ))
        fit = self.fit

        def vind(dm1):
            d = np.asarray(dm1)
            if d.shape[-2:] != (self.mol.nao, self.mol.nao):
                raise ValueError('ADFT: response expects trailing AO dimensions')
            if self._fac == 2:
                vx = fit.vx(solutions[0].response(.5 * fit.q(d)))
                total = d
            else:
                if d.ndim < 3 or d.shape[0] != 2:
                    raise ValueError('ADFT: response expects the spin axis first')
                vx = np.array([fit.vx(x.response(fit.q(p)))
                               for x, p in zip(solutions, d)])
                total = d[0] + d[1]
            return vx + fit.j(total) if with_j else vx
        return vind

    def nuc_grad_method(self):
        return _Gradient(self)

    Gradients = nuc_grad_method

    def _adft_skeleton(self, d, p):
        """Derivative of Tr p V_ADFT[d] at fixed per-spin d and p for RPA."""
        f = self._fac
        d, p = np.asarray(d), np.asarray(p)
        return f * self.fit.x_gradient(d, self._solve(d), p) + self.fit.j_gradient(
            f * sum(d), f * sum(p))

    def _adft_kxc(self, dms):
        """Third derivative of the stationary exchange along density changes.

        Variation of the inverse electronic Hessian supplies a minus sign.
        The resulting trilinear form uses only first-order fitted a vectors.
        """
        e3 = 0.
        for x, dm in zip(self.exchange_fit(), dms):
            da = x.response(self.fit.q(dm) / self._fac)
            pair = np.einsum('ibp,jb->ijp', self.fit.contract_a(da), da)
            e3 -= 2 * self._fac * CX * np.einsum('ijp,kp->ijk', pair, da @ x._h)
        return e3 + e3.transpose(1, 2, 0) + e3.transpose(2, 0, 1)

    def RPA(self, **kwargs):
        """Direct RI-RPA with EXX evaluated on the ADFT reference orbitals."""
        return RPA(self, **kwargs)

    def density_fit(self, *args, **kwargs):
        raise NotImplementedError('ADFT already fits J and X. Use auxbasis and x_basis.')

    def Hessian(self, step=.002, order=4, *, analytic=False):
        """Nuclear Hessian. Choose analytic=True for full orbital and fit response."""
        if analytic:
            if step != .002 or order != 4:
                raise ValueError('ADFT: step and order apply only to numerical Hessians')
            from ._adft_hessian import AnalyticHessian
            return AnalyticHessian(self)
        return NumericalHessian(self, step, order)

    def raman_derivative(self, *, return_info=False, curvature_tol=1.e-6, residual_tol=1.e-7):
        """Static analytical d(alpha)/dR in (atom, xyz, field, field) order, bohr².

        With return_info, return a dictionary containing the derivative, static
        polarizability and first hyperpolarizability (a.u.) and residuals.
        The dense real electric response needs a stable zero-field reference.
        """
        from ._adft_raman import derivative
        result = derivative(self, curvature_tol, residual_tol)
        return result if return_info else result['derivative']

    def raman(self, hessian=None, *, mass=None, laser_nm=None, temperature=298.15):
        """Harmonic Raman activities in Å⁴/amu with static analytical derivatives.

        Use the analytical ADFT Hessian unless a Cartesian Hessian in Eh/bohr²
        is supplied. Optional masses are in amu. laser_nm requests relative
        Stokes weights at the given temperature in K.
        """
        from .vibrations import raman_modes
        result = self.raman_derivative(return_info=True)
        if hessian is None:
            hessian = self.Hessian(analytic=True).kernel()
        result.update(raman_modes(self.mol, hessian, result['derivative'], mass=mass,
                                  laser_nm=laser_nm, temperature=temperature))
        return result

    def TDA(self, frozen=None):
        return excitations(self, True, frozen)

    def TDDFT(self, frozen=None):
        return excitations(self, False, frozen)

    TDHF = TDDFT

    def to_gpu(self, *args, **kwargs):
        raise NotImplementedError('ADFT: conversion to GPU4PySCF is unsupported')


class RADFT(_SCF, scf.hf.RHF):
    """Spin-restricted analytic X-alpha SCF."""
    _fac = 2

    def gen_response(self, mo_coeff=None, mo_occ=None, singlet=None,
                     hermi=0, max_memory=None, with_nlc=True):
        return self._response(mo_coeff, mo_occ, singlet is None or bool(singlet))


class UADFT(_SCF, scf.uhf.UHF):
    """Spin-unrestricted analytic X-alpha SCF, including one-electron systems."""
    _fac = 1

    def gen_response(self, mo_coeff=None, mo_occ=None, with_j=True,
                     hermi=0, max_memory=None, with_nlc=True):
        return self._response(mo_coeff, mo_occ, with_j)


class _Gradient(rhf_grad.GradientsBase):
    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        mf, mol = self.base, self.mol
        if not mf.converged:
            raise ValueError('ADFT: converge the SCF before computing a gradient')
        if 'get_hcore' in vars(mf) or getattr(mf, 'with_solvent', None) is not None:
            raise NotImplementedError('ADFT gradient: modified core Hamiltonian or solvent')
        c = np.asarray(mf.mo_coeff if mo_coeff is None else mo_coeff)
        e = np.asarray(mf.mo_energy if mo_energy is None else mo_energy)
        occ = np.asarray(mf.mo_occ if mo_occ is None else mo_occ)
        dens = mf._spins(mf.make_rdm1(c, occ))
        total = mf._fac * dens.sum(axis=0)
        weighted = (c * (e * occ)[..., None, :]) @ c.swapaxes(-1, -2)
        if weighted.ndim == 3:
            weighted = weighted.sum(axis=0)
        h1 = self.hcore_generator(mol)
        g = np.array([np.einsum('xij,ij->x', h1(i), total) for i in range(mol.natm)])
        g -= 2 * _by_atom(mol, np.einsum('xij,ij->xi', self.get_ovlp(mol), weighted))
        g += mf.fit.j_gradient(total)
        g += mf._fac * mf.fit.x_gradient(dens, mf._solve(dens))
        return g if atmlst is None else g[list(atmlst)]


def ADFT(mol, *, unrestricted=None, **kwargs):
    """Build a restricted (spin zero) or unrestricted analytic X-alpha SCF.

    Use alpha=2/3 (Slater exchange), 'HF', 'CC', a positive scalar, or an
    element dictionary. The J basis is contracted and defaults to def2/J.
    x_basis defaults to that same source before angular cutoffs, followed
    by uncontracting and s-exponent scaling. Use x_basis_from_output to read
    an explicit XFit basis. All density and geometry derivatives include
    the chain rule for element-dependent alpha. With fit_backend='gpu',
    CuPy holds and contracts the cubic exchange tensor on the device.
    The driver, integrals and remaining linear algebra run on the host.
    """
    if unrestricted is None:
        unrestricted = mol.spin != 0
    return (UADFT if unrestricted else RADFT)(mol, **kwargs)
