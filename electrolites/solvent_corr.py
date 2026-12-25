"""Continuum solvation of single-reference correlation methods (C06).

The reference is a converged SCF of PySCF or GPU4PySCF with ``.PCM()`` or
``.SMD()``. Its reaction field enters the correlated method through the
orbitals, the Fock matrix and the response. ``docs/M3_SOLVENT_CORR.md`` has the
equations, the coupling schemes and the checks.

    mf = scf.RHF(mol).PCM().run()
    MP2(mf, frozen=1).run().gradient()              # also kappa, SCS, KS orbitals
    double_hybrid(mol, 'B2PLYP', pcm).run().gradient()
    OOMP2(mf, kappa=1.45).run().gradient()
    RPA(mf_ks).run().gradient()
    cc_family(mf, 'qcisd(t)')
    CCSD(mf, scheme='ptes').run().ccsd_t()

``in_field(mf)`` is a vacuum mean field that carries the reaction field in its
core Hamiltonian, for any other energy method (scheme PTE).
"""
import numpy as np
from pyscf import lib
from pyscf.lib import logger

from . import oomp2, rpa
from ._population import array_module, host

__all__ = ['in_field', 'MP2', 'double_hybrid', 'OOMP2', 'RPA', 'cc_family', 'CCSD']

_PCM = ('C-PCM', 'CPCM', 'COSMO', 'IEF-PCM', 'IEFPCM', 'SS(V)PE')
SCHEMES = ('pte', 'pte(s)', 'ptes', 'pted')


# --------------------------------------------------------- reaction field
class Field:
    """Polarization energy G[D], quadratic in the total AO density D, with the
    cavity, charges and derivatives of the solvent model of ``mf``."""

    def __init__(self, mf):
        pcm = mf.with_solvent
        name = type(pcm).__name__
        if name not in ('PCM', 'SMD') or (name == 'PCM' and pcm.method.upper() not in _PCM):
            raise NotImplementedError(f'solvent model {name} {getattr(pcm, "method", "")}: '
                                      f'PCM ({", ".join(_PCM)}) or SMD expected')
        if pcm.frozen:
            raise ValueError('the reference has a frozen reaction field')
        self.xp = array_module(mf.mo_coeff if hasattr(mf.mo_coeff, 'ndim') else mf.mo_coeff[0])
        if any(c.__name__ == 'HF1e' for c in type(mf).__mro__):
            raise ValueError('the one-electron SCF class of PySCF ignores the solvent; '
                             'use scf.uhf.UHF(mol)')
        if name == 'SMD' and self.xp is np:
            raise NotImplementedError('SMD needs a GPU4PySCF reference')
        self.pcm = pcm.copy()               # the caches below are private
        self.pcm._intermediates = dict(pcm._intermediates or {})
        if not self.pcm._intermediates:
            self.pcm.build()
        self.e_cds = float(host(self.pcm.get_cds())) if name == 'SMD' else 0.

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
        """Nuclear derivative of G[d] + p . dG/dD[d] at fixed AO densities.
        Nonelectrostatic SMD terms are included once."""
        def g(x):
            return host(self.pcm.grad(self._dm(x)))
        de = g(d) if p is None else g(d) + .5*(g(d+p) - g(d-p))
        if type(self.pcm).__name__ == 'SMD':
            from gpu4pyscf.solvent.grad.smd import get_cds
            de = de + host(get_cds(self.pcm))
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
        raise ValueError('a mean field with a PCM or SMD solvent is needed')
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
    new.e_field = e + field.e_cds - float((v*dm).sum())
    if 'get_hcore' in vars(new):
        # an operator set by the user would hide the method of the mixin
        hcore = new.get_hcore
        new.get_hcore = lambda *args: hcore(*args) + new.v_field
    return lib.set_class(new, (_InField, new.__class__))


# ------------------------------------------------------------ RPA and MP2
class RPA(rpa.RPA):
    """``rpa.RPA`` with the reaction field of the reference SCF. The energy is
    E_HF[D] + G[D] + E_c with the KS or HF density D."""

    def __init__(self, mf, *args, **kwargs):
        self.field = None
        if _solvated(mf):
            mf = in_field(mf)
            self.field = mf.field
        super().__init__(mf, *args, **kwargs)

    def _derivative(self, relaxed=True):
        self._w = super()._derivative(relaxed)
        return self._w

    def gradient(self, grid_response=False):
        """Nuclear gradient of e_tot, (natm, 3) in Eh/Bohr."""
        de = super().gradient(grid_response)
        w, self._w = self._w, None
        if self.field is not None:
            fac = w['fac']
            d = fac*sum(c @ c.T for c in w['co'])
            p = fac*sum(c @ x @ c.T for c, x in zip(w['c'], w['prel']))
            de = de + self.field.grad(d, p)
        self.de = de
        return de


class MP2(RPA):
    """DF-MP2 energy, relaxed density and gradient on RHF, UHF, RKS or UKS
    orbitals, in solution (PTE) or in vacuum.

    With a KS reference this is the double-hybrid energy E_KS + E2.
    ``c_os`` and ``c_ss`` scale the spin components, and one of ``kappa``,
    ``sigma``, ``sigma2`` selects a regularizer of ``oomp2``. ``frozen`` is as
    in ``rpa.RPA``. The driver of the relaxed density is that of ``rpa.RPA``."""

    def __init__(self, mf, auxbasis=None, frozen=None, c_os=1., c_ss=1., kappa=None,
                 sigma=None, sigma2=None):
        from pyscf import df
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
    ``solvent`` is a PCM or SMD object of the matching program, or None."""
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


class OOMP2(oomp2.OOMP2):
    """``oomp2.OOMP2`` in the reaction field of its own determinant.

    E[C] = E_HF[C] + G[D_ref] + E2[C], where the Fock matrix in E2 contains
    the reaction field of D_ref. All rotations are optimized for E."""

    def __init__(self, mf, *args, **kwargs):
        if not _solvated(mf):
            raise ValueError('a mean field with a PCM or SMD solvent is needed')
        self.field = Field(mf)
        super().__init__(mf.undo_solvent(), *args, **kwargs)

    def _setup(self):
        super()._setup()
        e, v = self.field(self.xp.zeros_like(self.h1))
        self.h1 = self.h1 + v
        self._e0 = e + self.field.e_cds

    def _g(self, left, right):
        d = self.weight*sum(a @ b.T for a, b in zip(left, right))
        return super()._g(left, right) + self.field.linear(d)

    def _evaluate(self, c, density=True):
        r = super()._evaluate(c, density)
        r['e_ref'] += self._e0
        r['e_tot'] += self._e0
        return r

    def gradient(self):
        """Analytic nuclear gradient in Hartree/Bohr, (natm, 3)."""
        r, w = self._solution(), self.weight
        d = w*sum(c[:, :n] @ c[:, :n].T for c, n in zip(r['c'], self.nocc))
        p = w*sum(c @ x @ c.T for c, x in zip(r['c'], r['p']))
        return super().gradient() + self.field.grad(d, p)


# ---------------------------------------------------------- coupled cluster
def cc_family(mf, method, **kwargs):
    """``cc_family.kernel`` in the reaction field of the reference (PTE)."""
    from . import cc_family as module
    return module.kernel(in_field(mf), method, **kwargs)


class CCSD(lib.StreamObject):
    """CCSD on RHF or UHF in a polarizable continuum.

    scheme
        'pte'     reaction field of the reference;
        'pte(s)'  the same amplitudes, plus G2 of the singles density;
        'ptes'    singles density coupled to the amplitude equations;
        'pted'    self-consistent field of the unrelaxed CCSD density.

    PySCF solves the equations on the CPU, with the integrals of the SCF or
    fitted in ``auxbasis``. ``dfccsd`` and ``dfuccsd`` solve them for a
    GPU4PySCF reference, always with fitted integrals."""

    conv_tol = 1e-10
    conv_tol_normt = 1e-8
    max_cycle = 100
    conv_tol_field = 1e-9       # change of the energy and of the field
    max_cycle_field = 40

    def __init__(self, mf, scheme='ptes', frozen=None, auxbasis=None):
        self.scheme = str(scheme).lower().replace(' ', '')
        if self.scheme not in SCHEMES:
            raise ValueError(f'unknown scheme {scheme!r}: {", ".join(SCHEMES)}')
        if mf.istype('KohnShamDFT') or hasattr(mf, 'xc'):
            raise NotImplementedError('a Hartree-Fock reference is required')
        self._scf = in_field(mf)
        self.mol, self.field, self.xp = mf.mol, self._scf.field, self._scf.field.xp
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.uhf = mf.istype('UHF')
        self.gpu = self.xp is not np
        self.cc = self._solver(mf.undo_solvent(), frozen, auxbasis)
        self.e_ref = float(mf.e_tot)
        self.e_corr = self.e_solvent = self.e_t = None
        self.converged, self.cycles = False, 0

    def _solver(self, bare, frozen, auxbasis):
        if self.gpu:
            # built from the plain SCF; the Fock matrices come from self._scf
            from .dfccsd import DFCCSD
            from .dfuccsd import DFUCCSD
            cc = (DFUCCSD if self.uhf else DFCCSD)(bare, frozen=frozen, auxbasis=auxbasis)
            cc._gscf = self._scf
        elif auxbasis is None:
            from pyscf import cc as module
            cc = module.CCSD(self._scf, frozen=frozen)
        else:
            from pyscf import df
            from pyscf.cc import dfccsd, dfuccsd
            cc = (dfuccsd.UCCSD if self.uhf else dfccsd.RCCSD)(self._scf, frozen=frozen)
            cc.with_df = df.DF(self.mol, auxbasis)
        cc.verbose = max(0, self.verbose-1)
        return cc

    def _active(self):
        """Active (occupied, virtual) orbitals per spin."""
        cc, xp = self.cc, self.xp
        mask, c, no = cc.get_frozen_mask(), cc.mo_coeff, cc.nocc
        if not self.uhf:
            mask, c, no = [mask], [c], [no]
        out = []
        for m, x, n in zip(mask, c, no):
            x = xp.asarray(x)[:, xp.asarray(m)]
            out.append((x[:, :n], x[:, n:]))
        return out

    def _set_field(self, v):
        """Add the AO operator ``v`` (None: nothing) to the canonical Fock matrix."""
        cc, xp = self.cc, self.xp
        if self.gpu:
            fao = self._fao0 if v is None else [f+v for f in self._fao0]
            if self.uhf:
                cc._fao, cc._eris = tuple(fao), None
            else:
                self._scf.v_field = self._v0 if v is None else self._v0+v
            return
        eris, f = self.eris, list(self._f0)
        if v is not None:
            f = [x + np.hstack(c).T @ v @ np.hstack(c) for x, c in zip(f, self._orb)]
        e = [x.diagonal().copy() for x in f]
        if self.uhf:
            eris.focka, eris.fockb = f
            eris.fock, eris.mo_energy = tuple(f), tuple(e)
        else:
            eris.fock, eris.mo_energy = xp.asarray(f[0]), e[0]

    def _solve(self, v, lagrange, start):
        """Amplitudes, and Lambda on request, in the additional field v."""
        cc = self.cc
        cc.conv_tol, cc.conv_tol_normt = self.conv_tol, self.conv_tol_normt
        cc.max_cycle = self.max_cycle
        self._set_field(v)
        cc.ccsd(*(start or (None, None))[:2], eris=self.eris)
        ok = cc.converged
        if lagrange:
            l1, l2 = start[2:] if start and len(start) > 2 else (None, None)
            with lib.temporary_env(cc, _scf=self._scf if self.gpu else cc._scf):
                cc.solve_lambda(cc.t1, cc.t2, l1, l2, eris=self.eris)
            ok = ok and cc.converged_lambda
        return bool(ok), float(cc.e_corr)

    def _singles(self):
        """AO density of <0|exp(-T) p+q exp(T)|0>: the singles amplitudes."""
        t1 = self.cc.t1 if self.uhf else [self.cc.t1]
        d = sum(o @ self.xp.asarray(t) @ x.T for (o, x), t in zip(self._orb, t1))
        return .5*(d+d.T)*(1. if self.uhf else 2.)

    def _correlation_dm(self):
        """Unrelaxed CCSD density minus the reference density, AO basis."""
        if self.gpu and not self.uhf:
            from .ccsd_rdm_gpu import make_rdm1
            dm = make_rdm1(self.cc, ao_repr=True)
        else:
            dm = self.cc.make_rdm1(ao_repr=True)
        dm = [self.xp.asarray(x) for x in dm] if self.uhf else [self.xp.asarray(dm)]
        d0 = self.xp.asarray(self._scf.make_rdm1()).view(self.xp.ndarray)
        d = sum(dm) - _total(d0)
        return .5*(d+d.T)

    def kernel(self):
        """Correlation energy, including the explicit solvent term."""
        cc, log = self.cc, logger.new_logger(self)
        self._orb, self.eris = self._active(), None
        if not self.gpu:
            self.eris = cc.ao2mo(cc.mo_coeff)
            self._f0 = ([self.eris.focka.copy(), self.eris.fockb.copy()] if self.uhf
                        else [self.eris.fock.copy()])
        elif self.uhf:
            f = self.xp.asarray(self._scf.get_fock(dm=self._scf.make_rdm1()))
            self._fao0 = [f[0], f[1]]
        else:
            self._fao0, self._v0 = [], self._scf.v_field
        pted = self.scheme == 'pted'
        self.e_t = None
        self.converged, e = self._solve(None, pted, None)
        self.e_solvent, self.cycles = 0., 0
        if self.scheme == 'pte(s)':
            d = self._singles()
            self.e_solvent = .5*float((self.field.linear(d)*d).sum())
            e += self.e_solvent
        elif self.scheme != 'pte':
            e = self._couple(pted, e, log)
        self.e_corr = e
        log.note('E(CCSD, %s) = %.12f  E_corr = %.12f  solvent term = %.3e',
                 self.scheme.upper(), self.e_tot, self.e_corr, self.e_solvent)
        return e

    def _couple(self, pted, e, log):
        # PTES: half of the field of the singles; PTED: the field of the density
        density = self._correlation_dm if pted else self._singles
        fac, last, v, diis = 1. if pted else .5, e, None, lib.diis.DIIS()
        diis.verbose, cc, ok = 0, self.cc, False
        d = density()
        new = fac*self.field.linear(d)
        for self.cycles in range(1, self.max_cycle_field+1):
            v = new if v is None else self.xp.asarray(
                diis.update(host(new), xerr=host(new-v)))
            start = (cc.t1, cc.t2) + ((cc.l1, cc.l2) if pted else ())
            ok, e = self._solve(v, pted, start)
            d = density()
            full = self.field.linear(d)
            new = fac*full
            self.e_solvent = .5*float((full*d).sum())
            # replace the interaction with the input field by that of the output
            e += self.e_solvent - float((v*d).sum())
            change = float(abs(new-v).max())
            log.info('field cycle %d  E_corr = %.12f  dE = %.2e  |dv| = %.2e', self.cycles, e,
                     e-last, change)
            if abs(e-last) < self.conv_tol_field and change < self.conv_tol_field:
                break
            last = e
        else:
            ok = False
        self.converged = ok
        if not ok:
            log.warn('CCSD in solution (%s) not converged', self.scheme.upper())
        return e

    @property
    def e_tot(self):
        return self.e_ref + self.e_corr + (self.e_t or 0.)

    def ccsd_t(self):
        """(T) from the amplitudes of the scheme and the canonical orbitals of the
        reference field. Afterwards ``e_tot`` includes it."""
        if not self.converged:
            raise ValueError('converge the CCSD equations first')
        cc = self.cc
        self._set_field(None)
        with lib.temporary_env(cc, _scf=self._scf if self.gpu else cc._scf):
            self.e_t = float(cc.ccsd_t(cc.t1, cc.t2, self.eris))
        return self.e_t

    def make_rdm1(self):
        """Unrelaxed AO density, spin-summed, for 'pte' and 'pted'."""
        if self.scheme not in ('pte', 'pted'):
            raise NotImplementedError('densities of PTE(S) and PTES')
        if self.scheme == 'pte' and self.cc.l1 is None:
            with lib.temporary_env(self.cc, _scf=self._scf if self.gpu else self.cc._scf):
                self.cc.solve_lambda(self.cc.t1, self.cc.t2, eris=self.eris)
            if not self.cc.converged_lambda:
                raise RuntimeError('Lambda equations not converged')
        d0 = self.xp.asarray(self._scf.make_rdm1()).view(self.xp.ndarray)
        return _total(d0) + self._correlation_dm()
