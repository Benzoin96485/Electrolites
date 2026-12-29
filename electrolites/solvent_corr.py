"""DF-MP2 and double hybrids in the reference PCM reaction field.

    mf = scf.RHF(mol).PCM().run()
    MP2(mf, frozen=1).run().gradient()
    double_hybrid(mol, 'B2PLYP', pcm).run().gradient()

See docs/M3_SOLVENT_CORR.md for the reference-field and density conventions.
"""
from numbers import Real

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from . import oomp2, rpa
from ._population import array_module, host

__all__ = ['in_field', 'MP2', 'double_hybrid']

_PCM = ('C-PCM', 'CPCM', 'COSMO', 'IEF-PCM', 'IEFPCM', 'SS(V)PE')


# --------------------------------------------------------- reaction field
class Field:
    """Polarization energy G[D], quadratic in the total AO density D, with the
    cavity, charges and derivatives of the solvent model of ``mf``."""

    def __init__(self, mf):
        pcm = mf.with_solvent
        name = type(pcm).__name__
        if name != 'PCM' or pcm.method.upper() not in _PCM:
            raise NotImplementedError(f'solvent model {name} {getattr(pcm, "method", "")}: '
                                      f'PCM ({", ".join(_PCM)}) expected')
        if pcm.frozen:
            raise ValueError('the reference has a frozen reaction field')
        self.xp = array_module(mf.mo_coeff if hasattr(mf.mo_coeff, 'ndim') else mf.mo_coeff[0])
        if any(c.__name__ == 'HF1e' for c in type(mf).__mro__):
            raise ValueError('the one-electron SCF class of PySCF ignores the solvent; '
                             'use scf.uhf.UHF(mol)')
        self.pcm = pcm.copy()               # the caches below are private
        self.pcm._intermediates = dict(pcm._intermediates or {})
        if not self.pcm._intermediates:
            self.pcm.build()

    def _dm(self, dm):
        dm = self.xp.asarray(dm).view(self.xp.ndarray)
        return .5*(dm+dm.T)

    def __call__(self, dm):
        """(G, dG/dD) at the total density."""
        e, v = self.pcm._get_vind(self._dm(dm))
        v = self.xp.asarray(v)
        return float(e), .5*(v+v.T)

    def linear(self, dm):
        """The part of dG/dD that is linear in the density, B[dm]."""
        dm = self._dm(dm)
        return self._dm(self.pcm._B_dot_x(dm).reshape(dm.shape))

    def grad(self, d, p=None):
        """Nuclear derivative of G[d] + p . dG/dD[d] at fixed AO densities."""
        def g(x):
            return host(self.pcm.grad(self._dm(x)))
        de = g(d) if p is None else g(d) + .5*(g(d+p) - g(d-p))
        return de


class _InField:
    """SCF mixin: the reaction field of the converged density is part of the
    core Hamiltonian, and that of a perturbed density part of the response."""
    __name_mixin__ = 'InField'
    _keys = {'field', 'v_field', 'e_field'}

    def get_hcore(self, mol=None):
        return super().get_hcore(mol) + self.v_field

    def energy_nuc(self):
        return super().energy_nuc() + self.e_field

    def gen_response(self, *args, **kwargs):
        vind, field = super().gen_response(*args, **kwargs), self.field
        uhf = self.istype('UHF')

        def with_solvent(dm):
            v = vind(dm)
            x = field.xp.asarray(dm).view(field.xp.ndarray)
            n = x.shape[-1]
            y = (x[0] + x[1] if uhf else x).reshape(-1, n, n)
            y = field.xp.stack([field.linear(z) for z in y])
            return v + y.reshape(x.shape[1:] if uhf else x.shape)
        return with_solvent


def _total(dm):
    return dm if dm.ndim == 2 else dm[0] + dm[1]


def _solvated(mf):
    return getattr(mf, 'with_solvent', None) is not None


def in_field(mf):
    """The converged ``mf`` without its solvent object, with the reaction field
    in the core Hamiltonian. At the density of ``mf`` the Fock matrix and the
    total energy are those of ``mf``. Correlation energies computed with
    this object belong to the scheme PTE."""
    if not _solvated(mf):
        raise ValueError('a mean field with a PCM solvent is needed')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    if mf.istype('ROHF') or mf.istype('GHF'):
        raise NotImplementedError('RHF/RKS or UHF/UKS reference expected')
    field = Field(mf)
    dm = _total(field.xp.asarray(mf.make_rdm1()).view(field.xp.ndarray))
    e, v = field(dm)
    new = mf.undo_solvent()
    new.scf_summary = dict(getattr(mf, 'scf_summary', None) or {})
    new.field, new.v_field = field, v
    new.e_field = e - float((v*dm).sum())
    if 'get_hcore' in vars(new):
        # an operator set by the user would hide the method of the mixin
        hcore = new.get_hcore
        new.get_hcore = lambda *args: hcore(*args) + new.v_field
    return lib.set_class(new, (_InField, new.__class__))


class _FieldResponse(rpa.RPA):
    """Add the reference reaction field to the common density and gradient driver."""

    _gradient_inputs = None

    def __init__(self, mf, *args, **kwargs):
        self.field = None
        if _solvated(mf):
            mf = in_field(mf)
            self.field = mf.field
        super().__init__(mf, *args, **kwargs)

    def _derivative(self, relaxed=True):
        w = super()._derivative(relaxed)
        if self._gradient_inputs is not None:
            # The solvent gradient needs only these densities. Keep the
            # three-index derivative tensors local to the response driver.
            self._gradient_inputs.update({k: w[k] for k in ('fac', 'c', 'co', 'prel')})
        return w

    def gradient(self, grid_response=False):
        """Nuclear gradient of e_tot, (natm, 3) in Eh/Bohr."""
        if self.field is None:
            return super().gradient(grid_response)
        w = {}
        with lib.temporary_env(self, _gradient_inputs=w):
            de = super().gradient(grid_response)
        fac = w['fac']
        d = fac*sum(c @ c.T for c in w['co'])
        p = fac*sum(c @ x @ c.T for c, x in zip(w['c'], w['prel']))
        self.de = de + self.field.grad(d, p)
        return self.de


class MP2(_FieldResponse):
    """DF-MP2 energy, relaxed density and gradient on RHF, UHF, RKS or UKS
    orbitals, in solution (PTE) or in vacuum.

    With a KS reference this is the double-hybrid energy E_KS + E2.
    ``c_os`` and ``c_ss`` scale the spin components, and one of ``kappa``,
    ``sigma``, ``sigma2`` selects a regularizer of ``oomp2``. ``frozen`` is as
    in ``rpa.RPA``. The driver of the relaxed density is that of ``rpa.RPA``."""

    def __init__(self, mf, auxbasis=None, frozen=None, c_os=1., c_ss=1., kappa=None,
                 sigma=None, sigma2=None):
        from pyscf import df
        if any(isinstance(c, bool) or not isinstance(c, Real) or not np.isfinite(c)
               for c in (c_os, c_ss)):
            raise ValueError('MP2 spin scale factors must be finite real numbers')
        super().__init__(mf, frozen, auxbasis or df.make_auxbasis(mf.mol, mp2fit=True))
        self.reg = oomp2._Regularizer(kappa, sigma, sigma2)
        self.c_os, self.c_ss = c_os, c_ss
        self.e_os = self.e_ss = None

    e_ref = property(lambda self: self.e_hf)

    def kernel(self):
        """Scaled correlation energy; also sets e_ref and e_tot."""
        w = self._prepare()
        self.e_hf = float(self._scf.e_tot)
        self.e_corr = self._correlation(w)
        logger.note(self, 'E(MP2) = %.12f  E_ref = %.12f  E_corr = %.12f', self.e_tot,
                    self.e_ref, self.e_corr)
        return self.e_corr

    def _exx_fock(self, w):
        # the reference is stationary: no contribution to the Z-vector equation
        return float(self._scf.e_tot), [w['back'].xp.zeros((self.mol.nao,)*2)]*len(w['c'])

    def _correlation(self, w, deriv=False):
        xp, b, fac = w['back'].xp, w['b'], w['fac']
        eo = [e[:n][xp.asarray(a)] for e, n, a in zip(w['e'], w['no'], w['act'])]
        ev = [e[n:] for e, n in zip(w['e'], w['no'])]
        if xp is np:
            free = max(self.mol.max_memory - lib.current_memory()[0], 200)*1e6
        else:
            from .dfmp2_grad import _free
            free = _free()
        poo, pvv, gam = [], [], []
        self.e_os = self.e_ss = 0.
        for s in range(len(b)):
            out = [0., 0., 0.]
            for t, scale, same in (((s+1) % len(b), self.c_os, False), (s, self.c_ss, True)):
                if scale == 0 or (not deriv and not same and s):
                    continue
                blk = max(1, int(.5*free/48/max(1, len(ev[t])*b[s].shape[0]*b[s].shape[1])))
                e, *x = oomp2._pair_terms(xp, self.reg, b[t], eo[t], ev[t], b[s], eo[s], ev[s],
                                          scale, same, blk, deriv)
                if same:
                    self.e_ss += fac*e
                elif s == 0:
                    self.e_os += e
                out = [u+v for u, v in zip(out, x)]
            for lst, x, shape in zip((poo, pvv, gam), out,
                                     ((len(eo[s]),)*2, (len(ev[s]),)*2, b[s].shape)):
                lst.append(x if hasattr(x, 'shape') else xp.zeros(shape))
        e = self.e_os + self.e_ss
        if not deriv:
            return e
        return e, [.5*(x+x.T) for x in poo], [.5*(x+x.T) for x in pvv], gam

    def _derivative(self, relaxed=True):
        w = super()._derivative(relaxed)
        w['exx_energy'] = False
        return w

    def quadrature_report(self, *args, **kwargs):
        raise NotImplementedError('MP2 has no frequency quadrature')

    plasmon_energy = quadrature_report

    def gradient(self, grid_response=False):
        """Nuclear gradient of e_tot, (natm, 3) in Eh/Bohr. grid_response (host
        only) includes the motion of the KS quadrature grid."""
        de = super().gradient(grid_response)
        g = self._scf.nuc_grad_method()
        g.verbose = 0
        if grid_response and hasattr(self._scf, 'xc'):
            g.grid_response = True
        self.de = de - host(g.grad_nuc(self.mol)) + host(g.kernel())
        return self.de


def double_hybrid(mol, xc='B2PLYP', solvent=None, gpu=False, density_fit=False, auxbasis=None,
                  ri_auxbasis=None, frozen=None, unrestricted=None, grid_level=None,
                  conv_tol=1e-10):
    """Converged KS part and ``MP2`` object (call ``run()``) of a double hybrid.

    ``xc`` is a name from ``dhdft.PARAMETERS`` or (xc string, c_os, c_ss).
    ``solvent`` is a PCM object of the matching program, or None."""
    from .dhdft import PARAMETERS
    if isinstance(xc, str):
        table = {k.replace('-', ''): v for k, v in PARAMETERS.items()}
        key = xc.upper().replace('-', '').replace('_', '')
        if key not in table:
            raise KeyError(f'unknown double hybrid {xc!r}; give (xc, c_os, c_ss)')
        xc = table[key]
    name, c_os, c_ss = xc
    if gpu:
        from gpu4pyscf import dft

        from . import xc_omega
        xc_omega.apply()
    else:
        from pyscf import dft
    mf = (dft.UKS if (mol.spin if unrestricted is None else unrestricted) else dft.RKS)(mol)
    mf.xc = name
    if grid_level is not None:
        mf.grids.level = grid_level
    if density_fit:
        mf = mf.density_fit(auxbasis=auxbasis)
    if solvent is not None:
        mf = getattr(mf, type(solvent).__name__)(solvent)
    mf.conv_tol = conv_tol
    mf.kernel()
    return MP2(mf, ri_auxbasis, frozen, c_os, c_ss)
